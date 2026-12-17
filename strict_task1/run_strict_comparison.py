"""Unified strict Task 1 comparison benchmark for all locally reproducible baselines + MNN-FEL.

Protocol (addresses R1-Comment 2, R2-Major 1, R2-Major 3, and R2-Major 5):
- Fixed unordered-pair-grouped 5-fold split (`splits/strict_5fold_seed42.npz`,
  Train 70% / Val 10% / Test 20%, grouped by (min(p_i, p_j), max(p_i, p_j))).
- Zero reverse-pair leakage across Train, Val, and Test.
- Fold-specific Train-only PPI graph (`KG2` for GNNs; Train-only positive graph walks
  for LPPI / MTV-PPI / HNSPPI).
- Model/checkpoint/hyperparameter selection strictly on Val; sealed Test evaluated ONCE.

Included Models (10 models in Table 1 order):
  LR_PPI, DPPI, LPPI, PIPR, MTV-PPI, HNSPPI, EResCNN, KGF-GNN, ESM-2, MNN-FEL
Excluded from local reproduction (documented for transparency):
  - WSRC_GE and MDNN: no local source implementations exist in the released repository.
  - TAGPPI: requires external DGL runtime and 3D residue contact maps absent from `CodeAndDataSets/dataset/`.
"""

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from baseline_features import (
    extract_3mer_word2vec,
    extract_fold_train_graph_embeddings,
    extract_onehot_sequences,
    extract_pipr_vec5_ctc,
    extract_sequence_descriptors,
    load_aligned_esm2_3b_embeddings,
    load_aligned_sequences,
)
from baseline_models import (
    DPPIModel,
    EResCNNSeqNet,
    ESM2PredictorNet,
    LRPPIModel,
    PIPRModel,
    VectorizedKGFGNN,
    run_erescnn_fold,
    run_hnsppi_fold,
    run_lppi_fold,
    run_mtv_ppi_fold,
)
from strict_eval_utils import (
    METRIC_NAMES,
    build_train_kg2_and_tensors,
    get_pair_tensors,
    load_shared_datasets,
    load_strict_splits,
    set_seed,
    summarize_5fold_metrics,
    train_and_validate_fold,
)
from strict_model import MNNFELConfig, MNNFELModel


ALL_MODELS = [
    "LR_PPI",
    "DPPI",
    "LPPI",
    "PIPR",
    "MTV-PPI",
    "HNSPPI",
    "EResCNN",
    "KGF-GNN",
    "ESM-2",
    "MNN-FEL",
]

TABLE_METRICS = ["ACC", "AUPR", "AUC", "PRE", "REC", "MCC"]


def safe_write_csv(df: pd.DataFrame, target_path: Path, retries: int = 10, delay: float = 0.5) -> bool:
    tmp_path = target_path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False)
    for attempt in range(retries):
        try:
            os.replace(tmp_path, target_path)
            return True
        except PermissionError:
            if attempt < retries - 1:
                time.sleep(delay)
    print(f"  [WARN] Could not overwrite {target_path}; jsonl backup preserved.", flush=True)
    return False


def verify_splits_zero_leakage(ppi_df: pd.DataFrame, splits: Dict[str, np.ndarray], folds: List[int]) -> None:
    p1 = ppi_df.iloc[:, 0].to_numpy(dtype=np.int64)
    p2 = ppi_df.iloc[:, 1].to_numpy(dtype=np.int64)
    keys = list(zip(np.minimum(p1, p2).tolist(), np.maximum(p1, p2).tolist()))
    for fold in folds:
        tr = splits[f"fold_{fold}_train"]
        va = splits[f"fold_{fold}_val"]
        te = splits[f"fold_{fold}_test"]
        k_tr = {keys[i] for i in tr}
        k_va = {keys[i] for i in va}
        k_te = {keys[i] for i in te}
        assert len(k_tr & k_va) == 0, f"Fold {fold}: Train/Val unordered key overlap!"
        assert len(k_tr & k_te) == 0, f"Fold {fold}: Train/Test unordered key overlap!"
        assert len(k_va & k_te) == 0, f"Fold {fold}: Val/Test unordered key overlap!"


def run_dry_check(
    selected_models: List[str],
    shared: Dict[str, object],
    splits: Dict[str, np.ndarray],
    data_dir: Path,
    code_root: Path,
    cache_dir: Path,
    device: torch.device,
) -> None:
    print("\n=== DRY RUN: Verifying splits, alignment, features, and forward passes on CPU ===", flush=True)
    verify_splits_zero_leakage(shared["ppi_df"], splits, [0, 1, 2, 3, 4])
    print("[OK] All 5 folds verified zero unordered-key leakage.", flush=True)

    seqs = load_aligned_sequences(data_dir)
    print(f"[OK] Aligned {len(seqs)} sequences with ProteinNumber.csv.", flush=True)

    desc = extract_sequence_descriptors(seqs, cache_dir)
    onehot = extract_onehot_sequences(seqs, cache_dir, max_len=512)
    vec5_path = code_root / "PIPR" / "embeddings" / "vec5_CTC.txt"
    vec5_ctc = extract_pipr_vec5_ctc(seqs, vec5_path, cache_dir, max_len=512)
    w2v_100 = extract_3mer_word2vec(seqs, cache_dir, dim=100, seed=42)
    esm2_3b_path = code_root / "MEL" / "ESM-2" / "esm2_3b_embeddings.pt"
    if esm2_3b_path.exists():
        esm2_3b = load_aligned_esm2_3b_embeddings(esm2_3b_path, data_dir / "ProteinNumber.csv")
    else:
        mask = (shared["esm_embeddings"].abs().sum(dim=-1) > 0).unsqueeze(-1).float()
        esm2_3b = (shared["esm_embeddings"].float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    print(
        f"[OK] Sequence features ready: ac_ct={desc['ac_ct_553'].shape}, "
        f"erescnn={desc['erescnn_573'].shape}, onehot={onehot.shape}, "
        f"vec5_ctc={vec5_ctc.shape}, w2v={w2v_100.shape}, esm2_3b={tuple(esm2_3b.shape)}",
        flush=True,
    )

    train_idx = splits["fold_0_train"]
    x_tr, y_tr, kg2 = build_train_kg2_and_tensors(shared["ppi_df"], train_idx, device)
    dummy_pairs = x_tr[:16].to(device)

    if "LR_PPI" in selected_models:
        f_std = (desc["ac_ct_553"] - desc["ac_ct_553"].mean(0)) / (desc["ac_ct_553"].std(0) + 1e-6)
        m = LRPPIModel(torch.tensor(f_std, dtype=torch.float32)).to(device)
        m.eval()
        out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] LR_PPI dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if "DPPI" in selected_models:
        m = DPPIModel(torch.tensor(onehot, dtype=torch.float32), chunk_size=512, use_checkpoint=False).to(device)
        m.eval()
        out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] DPPI dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if "PIPR" in selected_models:
        m = PIPRModel(torch.tensor(vec5_ctc, dtype=torch.float32), chunk_size=512, use_checkpoint=False).to(device)
        m.eval()
        out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] PIPR dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if "EResCNN" in selected_models:
        e_std = (desc["erescnn_573"] - desc["erescnn_573"].mean(0)) / (desc["erescnn_573"].std(0) + 1e-6)
        m = EResCNNSeqNet(torch.tensor(e_std, dtype=torch.float32)).to(device)
        m.eval()
        out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] EResCNN dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if "KGF-GNN" in selected_models:
        m = VectorizedKGFGNN(
            shared["kg1"], kg2, num_proteins=int(shared["num_proteins"]), use_checkpoint=False
        ).to(device)
        m.eval()
        out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] KGF-GNN dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if "ESM-2" in selected_models:
        m = ESM2PredictorNet(esm2_3b, dropout=0.5).to(device)
        m.eval()
        out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] ESM-2 dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if "MNN-FEL" in selected_models:
        m = MNNFELModel(
            shared["kg1"],
            kg2,
            shared["go_matrices"],
            shared["esm_embeddings"],
            MNNFELConfig(esm_chunk_size=64 if device.type == "cpu" else 512, use_checkpoint=False),
        ).to(device)
        m.eval()
        with torch.no_grad():
            out = m(dummy_pairs)
        assert out.shape == (16, 1) and torch.isfinite(out).all()
        print("[OK] MNN-FEL dummy forward:", tuple(out.shape), flush=True)
        del m; gc.collect()

    if any(name in selected_models for name in ("LPPI", "MTV-PPI", "HNSPPI", "EResCNN")):
        emb128 = extract_fold_train_graph_embeddings(
            shared["ppi_df"], train_idx, int(shared["num_proteins"]), cache_dir, fold=0, dim=128
        )
        emb100 = extract_fold_train_graph_embeddings(
            shared["ppi_df"], train_idx, int(shared["num_proteins"]), cache_dir, fold=0, dim=100
        )
        assert emb128.shape == (4283, 128) and emb100.shape == (4283, 100)
        print(f"[OK] Train-only graph embeddings ready: {emb128.shape}, {emb100.shape}", flush=True)

    print("=== DRY RUN PASSED SUCCESSFULLY ===", flush=True)


def generate_comparison_summaries(results_csv: Path, out_dir: Path, model_order: List[str]) -> None:
    if not results_csv.exists():
        return
    df = pd.read_csv(results_csv)
    if df.empty:
        return

    present_models = [m for m in model_order if m in set(df["model"].astype(str))]
    for m in sorted(set(df["model"].astype(str))):
        if m not in present_models:
            present_models.append(m)

    summary_rows = []
    summary_json: Dict[str, object] = {"models": {}}
    test_fold_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    for model_name in present_models:
        sub = df[df["model"] == model_name].sort_values("fold")
        test_list = [{m: float(r[f"test_{m}"]) for m in METRIC_NAMES} for _, r in sub.iterrows()]
        val_list = [{m: float(r[f"val_{m}"]) for m in METRIC_NAMES} for _, r in sub.iterrows()]
        test_stats = summarize_5fold_metrics(test_list)
        val_stats = summarize_5fold_metrics(val_list)

        if len(sub) == 5:
            test_fold_arrays[model_name] = {
                m: sub[f"test_{m}"].to_numpy(dtype=np.float64) for m in METRIC_NAMES
            }

        row_dict = {"model": model_name, "n_folds": len(sub)}
        for m in METRIC_NAMES:
            row_dict[f"test_{m}_mean"] = round(test_stats[m]["mean"], 6)
            row_dict[f"test_{m}_std"] = round(test_stats[m]["std"], 6)
            row_dict[f"test_{m}_ci95_half"] = round(test_stats[m]["ci95_half"], 6)
            row_dict[f"val_{m}_mean"] = round(val_stats[m]["mean"], 6)
        summary_rows.append(row_dict)
        summary_json["models"][model_name] = {
            "n_folds": len(sub),
            "test": test_stats,
            "val": val_stats,
        }

    # Friedman rank across all models with completed folds
    completed_models = [m for m in present_models if m in test_fold_arrays]
    friedman_ranks = {}
    if len(completed_models) >= 2:
        rank_matrix = np.zeros((len(TABLE_METRICS), len(completed_models)), dtype=np.float64)
        for m_idx, metric in enumerate(TABLE_METRICS):
            means = np.array(
                [summary_json["models"][mod]["test"][metric]["mean"] for mod in completed_models]
            )
            # Rank 1 = highest metric
            rank_matrix[m_idx] = stats.rankdata(-means, method="average")
        avg_ranks = rank_matrix.mean(axis=0)
        for mod, rk in zip(completed_models, avg_ranks):
            friedman_ranks[mod] = float(rk)
            summary_json["models"][mod]["friedman_rank"] = round(float(rk), 4)

    # Across-fold paired tests & metric-level Win/Loss (MNN-FEL vs each baseline)
    paired_rows = []
    metric_win_loss = {}
    exploratory_wilcoxon = {}
    t_crit_4 = float(stats.t.ppf(0.975, df=4))

    if "MNN-FEL" in test_fold_arrays:
        mnn_arrs = test_fold_arrays["MNN-FEL"]
        mnn_means = np.array([mnn_arrs[m].mean() for m in TABLE_METRICS])
        total_wins = 0
        total_losses = 0

        for base_name in completed_models:
            if base_name == "MNN-FEL":
                continue
            base_arrs = test_fold_arrays[base_name]
            base_means = np.array([base_arrs[m].mean() for m in TABLE_METRICS])
            wins = int((mnn_means > base_means).sum())
            losses = int((mnn_means < base_means).sum())
            total_wins += wins
            total_losses += losses
            metric_win_loss[base_name] = f"{wins}/{losses}"

            diff_vec = mnn_means - base_means
            if np.all(diff_vec == 0):
                p_exp = 1.0
            else:
                _, p_exp = stats.wilcoxon(mnn_means, base_means, alternative="greater")
            exploratory_wilcoxon[base_name] = float(p_exp)

            for metric in TABLE_METRICS:
                a = mnn_arrs[metric]
                b = base_arrs[metric]
                diff = a - b
                d_mean = float(diff.mean())
                d_std = float(diff.std(ddof=1))
                d_ci95 = t_crit_4 * d_std / math.sqrt(5.0)
                if np.allclose(diff, 0.0):
                    t_stat, p_tt = 0.0, 1.0
                    w_stat, p_w1 = 0.0, 1.0
                else:
                    t_res = stats.ttest_rel(a, b)
                    t_stat = float(t_res.statistic)
                    p_tt = float(t_res.pvalue)
                    w1 = stats.wilcoxon(a, b, alternative="greater", zero_method="wilcox")
                    w_stat = float(w1.statistic)
                    p_w1 = float(w1.pvalue)
                fold_wins = int((a > b).sum())
                fold_losses = int((a < b).sum())
                paired_rows.append(
                    {
                        "baseline": base_name,
                        "metric": metric,
                        "mnn_fel_mean": round(float(a.mean()), 6),
                        "baseline_mean": round(float(b.mean()), 6),
                        "delta_mean": round(d_mean, 6),
                        "delta_std": round(d_std, 6),
                        "delta_ci95_half": round(d_ci95, 6),
                        "fold_win_loss": f"{fold_wins}/{fold_losses}",
                        "paired_t_stat": round(t_stat, 4),
                        "paired_t_pvalue": p_tt,
                        "wilcoxon_stat": round(w_stat, 4),
                        "wilcoxon_p_one_sided": p_w1,
                    }
                )

        metric_win_loss["MNN-FEL"] = f"{total_wins}/{total_losses}"
        summary_json["paired_comparison_vs_mnn_fel"] = {
            "metric_win_loss": metric_win_loss,
            "exploratory_wilcoxon_p": exploratory_wilcoxon,
        }

    sum_df = pd.DataFrame(summary_rows)
    safe_write_csv(sum_df, out_dir / "strict_comparison_summary.csv")

    if paired_rows:
        paired_df = pd.DataFrame(paired_rows)
        safe_write_csv(paired_df, out_dir / "strict_comparison_paired_tests.csv")

    (out_dir / "strict_comparison_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    # Emit ready-to-paste LaTeX table snippet
    if completed_models:
        lines = [
            "% Auto-generated strict Task 1 comparison table (Train 70% / Val 10% / Test 20%, unordered-pair grouped)",
            "\\begin{table*}[!tbp]",
            "    \\centering",
            "    \\footnotesize",
            "    \\resizebox{\\textwidth}{!}{",
            "    \\renewcommand\\arraystretch{1.3}",
            f"    \\begin{{tabular}}{{c|{'c' * len(completed_models)}}}",
            "        \\toprule",
            "        \\textbf{Metric} & "
            + " & ".join(
                f"\\textbf{{{m} (ours)}}" if m == "MNN-FEL" else m for m in completed_models
            )
            + " \\\\",
            "        \\midrule",
        ]
        for metric in TABLE_METRICS:
            vals = [summary_json["models"][mod]["test"][metric]["mean"] for mod in completed_models]
            best_val = max(vals)
            cells = []
            for mod in completed_models:
                st = summary_json["models"][mod]["test"][metric]
                txt = f"{st['mean']:.4f}$\\pm${st['std']:.4f}"
                if abs(st["mean"] - best_val) < 1e-12:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            lines.append(f"        {metric:<4} & " + " & ".join(cells) + " \\\\")

        if "MNN-FEL" in test_fold_arrays:
            lines.append("        \\midrule")
            wl_cells = [
                f"\\textbf{{{metric_win_loss.get(mod, '-')}}}"
                if mod == "MNN-FEL"
                else metric_win_loss.get(mod, "-")
                for mod in completed_models
            ]
            lines.append("        Win/Loss & " + " & ".join(wl_cells) + " \\\\")
            p_cells = [
                "\\textbf{-}"
                if mod == "MNN-FEL"
                else f"{exploratory_wilcoxon[mod]:.4f}"
                for mod in completed_models
            ]
            lines.append("        $p$-value & " + " & ".join(p_cells) + " \\\\")
        if friedman_ranks:
            rk_cells = [
                f"\\textbf{{{friedman_ranks[mod]:.2f}}}"
                if mod == "MNN-FEL"
                else f"{friedman_ranks[mod]:.2f}"
                for mod in completed_models
            ]
            lines.append("        F-rank & " + " & ".join(rk_cells) + " \\\\")

        lines.extend(
            [
                "        \\bottomrule",
                "    \\end{tabular}",
                "    }",
                "    \\caption{Strict unordered-pair-grouped five-fold comparison with held-out validation model selection (70\\% train / 10\\% validation / 20\\% sealed test). Results are reported as Mean$\\pm$Std across five folds.}",
                "    \\label{tab:strict_comparison}",
                "    \\renewcommand{\\arraystretch}{1}",
                "\\end{table*}",
            ]
        )
        (out_dir / "strict_comparison_latex_table.tex").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    print(f"\n=== Strict Comparison Summary ({len(completed_models)} completed 5-fold models) ===", flush=True)
    for mod in present_models:
        st = summary_json["models"][mod]["test"]
        n_f = summary_json["models"][mod]["n_folds"]
        print(
            f"  {mod:8s} (n={n_f}) | "
            f"ACC={st['ACC']['mean']:.4f}+/-{st['ACC']['std']:.4f} | "
            f"AUPR={st['AUPR']['mean']:.4f}+/-{st['AUPR']['std']:.4f} | "
            f"AUC={st['AUC']['mean']:.4f}+/-{st['AUC']['std']:.4f} | "
            f"MCC={st['MCC']['mean']:.4f}+/-{st['MCC']['std']:.4f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified Strict Task 1 Comparison Benchmark (Train 70% / Val 10% / Test 20%)"
    )
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}", flush=True)

    data_dir = (SCRIPT_DIR.parent / "data") if (SCRIPT_DIR.parent / "data").exists() else (SCRIPT_DIR.parent / "CodeAndDataSets" / "dataset")
    code_root = SCRIPT_DIR.parents[1]
    split_path = SCRIPT_DIR / "splits" / "strict_5fold_seed42.npz"
    cache_dir = SCRIPT_DIR / "cache" / "baseline_features"
    out_dir = SCRIPT_DIR / "results" / "strict_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / "strict_comparison_results.csv"
    results_jsonl = out_dir / "strict_comparison_results.jsonl"

    shared = load_shared_datasets(data_dir, device)
    splits = load_strict_splits(split_path)
    verify_splits_zero_leakage(shared["ppi_df"], splits, args.folds)

    if args.dry_run:
        run_dry_check(args.models, shared, splits, data_dir, code_root, cache_dir, device)
        return

    # Load only required baseline feature caches
    need = set(args.models)
    need_seqs = bool(need & {"LR_PPI", "DPPI", "PIPR", "MTV-PPI", "HNSPPI", "EResCNN"})
    seqs = load_aligned_sequences(data_dir) if need_seqs else None
    desc = extract_sequence_descriptors(seqs, cache_dir) if need & {"LR_PPI", "MTV-PPI", "EResCNN"} else None
    onehot = extract_onehot_sequences(seqs, cache_dir, max_len=512) if "DPPI" in need else None
    vec5_ctc = (
        extract_pipr_vec5_ctc(
            seqs, code_root / "PIPR" / "embeddings" / "vec5_CTC.txt", cache_dir, max_len=512
        )
        if "PIPR" in need
        else None
    )
    w2v_100 = extract_3mer_word2vec(seqs, cache_dir, dim=100, seed=args.seed) if "HNSPPI" in need else None
    if "ESM-2" in need:
        esm2_3b_path = code_root / "MEL" / "ESM-2" / "esm2_3b_embeddings.pt"
        if esm2_3b_path.exists():
            esm2_3b = load_aligned_esm2_3b_embeddings(esm2_3b_path, data_dir / "ProteinNumber.csv")
        else:
            mask = (shared["esm_embeddings"].abs().sum(dim=-1) > 0).unsqueeze(-1).float()
            esm2_3b = (shared["esm_embeddings"].float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    else:
        esm2_3b = None

    completed = set()
    existing_rows = []
    if args.resume:
        merged = {}
        if results_csv.exists():
            for r in pd.read_csv(results_csv).to_dict("records"):
                merged[(str(r["model"]), int(r["fold"]))] = r
        if results_jsonl.exists():
            for line in results_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    merged[(str(r["model"]), int(r["fold"]))] = r
        existing_rows = list(merged.values())
        completed = set(merged.keys())
        if existing_rows:
            safe_write_csv(pd.DataFrame(existing_rows), results_csv)
        print(f"Resume enabled: {len(completed)} completed (model, fold) entries found.", flush=True)

    # Pre-cache per-fold tensors (Train is reverse-augmented; Val and Test stay un-augmented)
    fold_cache = {}
    for fold in args.folds:
        tr_idx = splits[f"fold_{fold}_train"]
        va_idx = splits[f"fold_{fold}_val"]
        te_idx = splits[f"fold_{fold}_test"]
        x_tr, y_tr, kg2 = build_train_kg2_and_tensors(shared["ppi_df"], tr_idx, device)
        x_va, y_va = get_pair_tensors(shared["ppi_df"], va_idx, device)
        x_te, y_te = get_pair_tensors(shared["ppi_df"], te_idx, device)
        fold_cache[fold] = {
            "train_idx": tr_idx,
            "x_train": x_tr,
            "y_train": y_tr,
            "kg2": kg2,
            "x_val": x_va,
            "y_val": y_va,
            "x_test": x_te,
            "y_test": y_te,
        }

    for model_idx, model_name in enumerate(args.models, start=1):
        ran_any = False
        for fold in args.folds:
            if (model_name, fold) in completed:
                print(f"[SKIP] ({model_idx}/{len(args.models)}) {model_name} fold={fold} already done.", flush=True)
                continue

            print(f"\n[RUN {model_idx}/{len(args.models)}] model={model_name} | fold={fold}", flush=True)
            set_seed(args.seed + fold)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            fc = fold_cache[fold]
            t0 = time.perf_counter()
            out = None

            if model_name == "LR_PPI":
                raw_feat = desc["ac_ct_553"]
                feat_std = (raw_feat - raw_feat.mean(axis=0)) / np.maximum(raw_feat.std(axis=0), 1e-6)
                m = LRPPIModel(torch.tensor(feat_std, dtype=torch.float32), dropout=0.3)
                m.pretrain_sae(device=device, epochs=15, lr=1e-3)
                out = train_and_validate_fold(
                    model=m,
                    x_train=fc["x_train"],
                    y_train=fc["y_train"],
                    x_val=fc["x_val"],
                    y_val=fc["y_val"],
                    epochs=args.epochs,
                    lr=5e-4,
                    weight_decay=1e-4,
                    batch_size=8192,
                    device=device,
                    selection_metric="ACC",
                    eval_test=(fc["x_test"], fc["y_test"]),
                )
                del m

            elif model_name == "DPPI":
                m = DPPIModel(torch.tensor(onehot, dtype=torch.float32), chunk_size=512, use_checkpoint=True)
                out = train_and_validate_fold(
                    model=m,
                    x_train=fc["x_train"],
                    y_train=fc["y_train"],
                    x_val=fc["x_val"],
                    y_val=fc["y_val"],
                    epochs=args.epochs,
                    lr=5e-4,
                    weight_decay=1e-4,
                    batch_size=8192,
                    device=device,
                    selection_metric="ACC",
                    eval_test=(fc["x_test"], fc["y_test"]),
                )
                del m

            elif model_name == "PIPR":
                m = PIPRModel(torch.tensor(vec5_ctc, dtype=torch.float32), chunk_size=512, use_checkpoint=True)
                out = train_and_validate_fold(
                    model=m,
                    x_train=fc["x_train"],
                    y_train=fc["y_train"],
                    x_val=fc["x_val"],
                    y_val=fc["y_val"],
                    epochs=args.epochs,
                    lr=1e-3,
                    weight_decay=1e-4,
                    batch_size=8192,
                    device=device,
                    selection_metric="ACC",
                    eval_test=(fc["x_test"], fc["y_test"]),
                )
                del m

            elif model_name == "LPPI":
                emb128 = extract_fold_train_graph_embeddings(
                    shared["ppi_df"],
                    fc["train_idx"],
                    int(shared["num_proteins"]),
                    cache_dir,
                    fold=fold,
                    dim=128,
                    seed=args.seed,
                )
                out = run_lppi_fold(
                    train_pairs=fc["x_train"].numpy(),
                    train_y=fc["y_train"].numpy().reshape(-1),
                    val_pairs=fc["x_val"].cpu().numpy(),
                    val_y=fc["y_val"].cpu().numpy().reshape(-1),
                    test_pairs=fc["x_test"].cpu().numpy(),
                    test_y=fc["y_test"].cpu().numpy().reshape(-1),
                    graph_emb_128=emb128,
                    seed=args.seed + fold,
                )

            elif model_name == "MTV-PPI":
                emb128 = extract_fold_train_graph_embeddings(
                    shared["ppi_df"],
                    fc["train_idx"],
                    int(shared["num_proteins"]),
                    cache_dir,
                    fold=fold,
                    dim=128,
                    seed=args.seed,
                )
                out = run_mtv_ppi_fold(
                    train_pairs=fc["x_train"].numpy(),
                    train_y=fc["y_train"].numpy().reshape(-1),
                    val_pairs=fc["x_val"].cpu().numpy(),
                    val_y=fc["y_val"].cpu().numpy().reshape(-1),
                    test_pairs=fc["x_test"].cpu().numpy(),
                    test_y=fc["y_test"].cpu().numpy().reshape(-1),
                    ct_343=desc["ct_343"],
                    graph_emb_128=emb128,
                    seed=args.seed + fold,
                )

            elif model_name == "HNSPPI":
                emb100 = extract_fold_train_graph_embeddings(
                    shared["ppi_df"],
                    fc["train_idx"],
                    int(shared["num_proteins"]),
                    cache_dir,
                    fold=fold,
                    dim=100,
                    seed=args.seed,
                )
                out = run_hnsppi_fold(
                    train_pairs=fc["x_train"].numpy(),
                    train_y=fc["y_train"].numpy().reshape(-1),
                    val_pairs=fc["x_val"].cpu().numpy(),
                    val_y=fc["y_val"].cpu().numpy().reshape(-1),
                    test_pairs=fc["x_test"].cpu().numpy(),
                    test_y=fc["y_test"].cpu().numpy().reshape(-1),
                    w2v_100=w2v_100,
                    node2vec_100=emb100,
                    device=device,
                    seed=args.seed + fold,
                )

            elif model_name == "EResCNN":
                out = run_erescnn_fold(
                    train_pairs=fc["x_train"].numpy(),
                    train_y=fc["y_train"].numpy().reshape(-1),
                    val_pairs=fc["x_val"].cpu().numpy(),
                    val_y=fc["y_val"].cpu().numpy().reshape(-1),
                    test_pairs=fc["x_test"].cpu().numpy(),
                    test_y=fc["y_test"].cpu().numpy().reshape(-1),
                    desc_573=desc["erescnn_573"],
                    device=device,
                    epochs=min(args.epochs, 30),
                    seed=args.seed + fold,
                )

            elif model_name == "KGF-GNN":
                m = VectorizedKGFGNN(
                    kg1=shared["kg1"],
                    kg2=fc["kg2"],
                    num_proteins=int(shared["num_proteins"]),
                    kg_dim=256,
                    ppi_dim=1024,
                    sample_number=20,
                    dropout=0.3,
                    use_checkpoint=True,
                )
                out = train_and_validate_fold(
                    model=m,
                    x_train=fc["x_train"],
                    y_train=fc["y_train"],
                    x_val=fc["x_val"],
                    y_val=fc["y_val"],
                    epochs=args.epochs,
                    lr=5e-4,
                    weight_decay=1e-2,
                    batch_size=8192,
                    device=device,
                    selection_metric="ACC",
                    eval_test=(fc["x_test"], fc["y_test"]),
                )
                del m

            elif model_name == "ESM-2":
                m = ESM2PredictorNet(esm2_3b, dropout=0.5)
                out = train_and_validate_fold(
                    model=m,
                    x_train=fc["x_train"],
                    y_train=fc["y_train"],
                    x_val=fc["x_val"],
                    y_val=fc["y_val"],
                    epochs=args.epochs,
                    lr=5e-4,
                    weight_decay=1e-4,
                    batch_size=8192,
                    device=device,
                    selection_metric="ACC",
                    eval_test=(fc["x_test"], fc["y_test"]),
                )
                del m

            elif model_name == "MNN-FEL":
                for chunk_sz in (512, 256):
                    m = None
                    try:
                        set_seed(args.seed + fold)
                        if device.type == "cuda":
                            torch.cuda.reset_peak_memory_stats(device)
                        cfg = MNNFELConfig(
                            pan_dim=32,
                            ppi_dim=512,
                            seq_dim=64,
                            go_dim=64,
                            sample_number=90,
                            gat_layers=1,
                            dropout=0.3,
                            num_proteins=int(shared["num_proteins"]),
                            esm_chunk_size=chunk_sz,
                        )
                        m = MNNFELModel(
                            kg1=shared["kg1"],
                            kg2=fc["kg2"],
                            go_matrices=shared["go_matrices"],
                            esm_embeddings=shared["esm_embeddings"],
                            cfg=cfg,
                        )
                        out = train_and_validate_fold(
                            model=m,
                            x_train=fc["x_train"],
                            y_train=fc["y_train"],
                            x_val=fc["x_val"],
                            y_val=fc["y_val"],
                            epochs=args.epochs,
                            lr=5e-4,
                            weight_decay=1e-4,
                            batch_size=8192,
                            device=device,
                            selection_metric="ACC",
                            eval_test=(fc["x_test"], fc["y_test"]),
                        )
                        break
                    except torch.cuda.OutOfMemoryError:
                        print(f"  [OOM] MNN-FEL fold={fold} hit OOM at chunk={chunk_sz}; retrying smaller.", flush=True)
                        if m is not None:
                            del m
                        gc.collect()
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                        if chunk_sz == 256:
                            raise
                    finally:
                        if m is not None:
                            del m

            elapsed = time.perf_counter() - t0
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == "cuda"
                else 0.0
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            val_m = out["best_val_metrics"]
            test_m = out["test_metrics"]
            row = {
                "model": model_name,
                "fold": fold,
                "epochs": args.epochs,
                "best_epoch": str(out["best_epoch"]),
                "elapsed_sec": round(elapsed, 2),
                "peak_vram_gb": round(peak_gb, 3),
                **{f"val_{m}": round(val_m[m], 6) for m in METRIC_NAMES},
                **{f"test_{m}": round(test_m[m], 6) for m in METRIC_NAMES},
            }
            existing_rows.append(row)
            with open(results_jsonl, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(row) + "\n")
            safe_write_csv(pd.DataFrame(existing_rows), results_csv)
            completed.add((model_name, fold))
            ran_any = True

            print(
                f"  [DONE] {model_name} fold={fold} ({out['best_epoch']}) | "
                f"test_ACC={test_m['ACC']:.4f} test_AUPR={test_m['AUPR']:.4f} "
                f"test_AUC={test_m['AUC']:.4f} test_MCC={test_m['MCC']:.4f} | "
                f"time={elapsed:.2f}s peak_vram={peak_gb:.2f}GB",
                flush=True,
            )

        if ran_any:
            generate_comparison_summaries(results_csv, out_dir, ALL_MODELS)

    generate_comparison_summaries(results_csv, out_dir, ALL_MODELS)


if __name__ == "__main__":
    main()
