"""Same-backbone ESM-2 (150M) strict Task 1 benchmark and comparison table generator.

Protocol (R1-Comment 2, R2-Major 1/3/5):
- Fixed unordered-pair-grouped 5-fold split (`splits/strict_5fold_seed42.npz`,
  Train 70% / Val 10% / Test 20%).
- Trains/loads `ESM-2 (150M)` using masked mean-pooled 640-D representations
  from `CodeAndDataSets/dataset/esm_token_embeddings512-640.pt` (identical sequence backbone to
  `MNN-FEL`) with `ESM2PredictorNet`.
- Preserves original `strict_comparison_*` files untouched and emits two sets:
  1. `strict_comparison_fair10_*`: 10-model fair comparison replacing `ESM-2 (3B)`
     with same-backbone `ESM-2 (150M)`.
  2. `strict_comparison_all11_*`: 11-model full comparison including both
     `ESM-2 (150M)` and `ESM-2 (3B)`.
"""

import argparse
import gc
import json
import math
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

from baseline_models import ESM2PredictorNet
from run_strict_comparison import (
    TABLE_METRICS,
    safe_write_csv,
    verify_splits_zero_leakage,
)
from strict_eval_utils import (
    METRIC_NAMES,
    build_train_kg2_and_tensors,
    get_pair_tensors,
    load_strict_splits,
    set_seed,
    summarize_5fold_metrics,
    train_and_validate_fold,
)


FAIR10_ORDER = [
    "LR_PPI",
    "DPPI",
    "LPPI",
    "PIPR",
    "MTV-PPI",
    "HNSPPI",
    "EResCNN",
    "KGF-GNN",
    "ESM-2 (150M)",
    "MNN-FEL",
]

ALL11_ORDER = [
    "LR_PPI",
    "DPPI",
    "LPPI",
    "PIPR",
    "MTV-PPI",
    "HNSPPI",
    "EResCNN",
    "KGF-GNN",
    "ESM-2 (150M)",
    "ESM-2 (3B)",
    "MNN-FEL",
]

BASE_RESULT_COLS = [
    "model",
    "fold",
    "epochs",
    "best_epoch",
    "elapsed_sec",
    "peak_vram_gb",
    *[f"val_{m}" for m in METRIC_NAMES],
    *[f"test_{m}" for m in METRIC_NAMES],
]


def build_esm2_150m_mean_embeddings(esm_token_emb: torch.Tensor) -> torch.Tensor:
    """Masked mean-pool (4283, 510, 640) token embeddings -> (4283, 640) float32."""
    mask = (esm_token_emb.abs().sum(dim=-1) > 0).unsqueeze(-1).float()
    summed = (esm_token_emb.float() * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    mean_emb = summed / counts
    assert mean_emb.shape == (esm_token_emb.size(0), esm_token_emb.size(2)), (
        f"Unexpected pooled shape: {tuple(mean_emb.shape)}"
    )
    assert torch.isfinite(mean_emb).all(), "Non-finite values in ESM-2 (150M) pooled embeddings!"
    return mean_emb


def generate_summary_bundle(
    results_csv: Path,
    out_dir: Path,
    model_order: List[str],
    prefix: str,
    caption_text: str,
    latex_label: str,
) -> None:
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

    completed_models = [m for m in present_models if m in test_fold_arrays]
    friedman_ranks: Dict[str, float] = {}
    if len(completed_models) >= 2:
        rank_matrix = np.zeros((len(TABLE_METRICS), len(completed_models)), dtype=np.float64)
        for m_idx, metric in enumerate(TABLE_METRICS):
            means = np.array(
                [summary_json["models"][mod]["test"][metric]["mean"] for mod in completed_models]
            )
            rank_matrix[m_idx] = stats.rankdata(-means, method="average")
        avg_ranks = rank_matrix.mean(axis=0)
        for mod, rk in zip(completed_models, avg_ranks):
            friedman_ranks[mod] = float(rk)
            summary_json["models"][mod]["friedman_rank"] = round(float(rk), 4)

    paired_rows = []
    metric_win_loss: Dict[str, str] = {}
    exploratory_wilcoxon: Dict[str, float] = {}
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

    safe_write_csv(pd.DataFrame(summary_rows), out_dir / f"{prefix}_summary.csv")
    if paired_rows:
        safe_write_csv(pd.DataFrame(paired_rows), out_dir / f"{prefix}_paired_tests.csv")
    (out_dir / f"{prefix}_summary.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )

    if completed_models:
        def _tex_name(m: str) -> str:
            escaped = m.replace("_", "\\_")
            return f"\\textbf{{{escaped} (ours)}}" if m == "MNN-FEL" else escaped

        lines = [
            f"% Auto-generated {prefix} strict Task 1 comparison table (Train 70% / Val 10% / Test 20%)",
            "\\begin{table*}[!tbp]",
            "    \\centering",
            "    \\footnotesize",
            "    \\resizebox{\\textwidth}{!}{",
            "    \\renewcommand\\arraystretch{1.3}",
            f"    \\begin{{tabular}}{{c|{'c' * len(completed_models)}}}",
            "        \\toprule",
            "        \\textbf{Metric} & " + " & ".join(_tex_name(m) for m in completed_models) + " \\\\",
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
                f"    \\caption{{{caption_text}}}",
                f"    \\label{{{latex_label}}}",
                "    \\renewcommand{\\arraystretch}{1}",
                "\\end{table*}",
            ]
        )
        (out_dir / f"{prefix}_latex_table.tex").write_text(
            "\n".join(lines), encoding="utf-8"
        )

    print(f"\n=== {prefix} Summary ({len(completed_models)} models) ===", flush=True)
    for mod in present_models:
        st = summary_json["models"][mod]["test"]
        n_f = summary_json["models"][mod]["n_folds"]
        rk_str = f"F-rank={friedman_ranks[mod]:.2f}" if mod in friedman_ranks else ""
        print(
            f"  {mod:13s} (n={n_f}) | "
            f"ACC={st['ACC']['mean']:.4f}+/-{st['ACC']['std']:.4f} | "
            f"AUPR={st['AUPR']['mean']:.4f}+/-{st['AUPR']['std']:.4f} | "
            f"AUC={st['AUC']['mean']:.4f}+/-{st['AUC']['std']:.4f} | "
            f"PRE={st['PRE']['mean']:.4f} | REC={st['REC']['mean']:.4f} | "
            f"MCC={st['MCC']['mean']:.4f}+/-{st['MCC']['std']:.4f} | {rk_str}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run/Resume ESM-2 (150M) 640-D baseline and build updated strict comparison tables"
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    print(f"Using device: {device}", flush=True)

    data_dir = (SCRIPT_DIR.parent / "data") if (SCRIPT_DIR.parent / "data").exists() else (SCRIPT_DIR.parent / "CodeAndDataSets" / "dataset")
    split_path = SCRIPT_DIR / "splits" / "strict_5fold_seed42.npz"
    out_dir = SCRIPT_DIR / "results" / "strict_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    orig_results_csv = out_dir / "strict_comparison_results.csv"
    esm150_csv = out_dir / "esm2_150m_results.csv"
    esm150_jsonl = out_dir / "esm2_150m_results.jsonl"

    esm150_completed = set()
    esm150_rows = []
    if args.resume:
        merged_150 = {}
        if esm150_csv.exists():
            for r in pd.read_csv(esm150_csv).to_dict("records"):
                merged_150[int(r["fold"])] = r
        if esm150_jsonl.exists():
            for line in esm150_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    merged_150[int(r["fold"])] = r
        esm150_rows = [merged_150[k] for k in sorted(merged_150.keys())]
        esm150_completed = set(merged_150.keys())
        if esm150_rows:
            safe_write_csv(pd.DataFrame(esm150_rows), esm150_csv)
        print(f"ESM-2 (150M) resume: {len(esm150_completed)} folds already completed.", flush=True)

    missing_folds = [f for f in args.folds if f not in esm150_completed]
    if missing_folds:
        ppi_df = pd.read_csv(data_dir / "event_encode.csv")
        splits = load_strict_splits(split_path)
        verify_splits_zero_leakage(ppi_df, splits, args.folds)

        esm_token_emb = torch.load(
            data_dir / "esm_token_embeddings512-640.pt",
            map_location="cpu",
            weights_only=False,
        )
        esm2_150m_mean = build_esm2_150m_mean_embeddings(esm_token_emb)
        del esm_token_emb
        gc.collect()

        for fold in missing_folds:
            print(f"\n[RUN] model=ESM-2 (150M) | fold={fold}", flush=True)
            set_seed(args.seed + fold)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            tr_idx = splits[f"fold_{fold}_train"]
            va_idx = splits[f"fold_{fold}_val"]
            te_idx = splits[f"fold_{fold}_test"]
            x_tr, y_tr, _ = build_train_kg2_and_tensors(ppi_df, tr_idx, device)
            x_va, y_va = get_pair_tensors(ppi_df, va_idx, device)
            x_te, y_te = get_pair_tensors(ppi_df, te_idx, device)

            t0 = time.perf_counter()
            m = ESM2PredictorNet(esm2_150m_mean, dropout=0.5)
            out = train_and_validate_fold(
                model=m,
                x_train=x_tr,
                y_train=y_tr,
                x_val=x_va,
                y_val=y_va,
                epochs=args.epochs,
                lr=5e-4,
                weight_decay=1e-4,
                batch_size=8192,
                device=device,
                selection_metric="ACC",
                eval_test=(x_te, y_te),
            )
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
                "model": "ESM-2 (150M)",
                "fold": int(fold),
                "epochs": args.epochs,
                "best_epoch": str(out["best_epoch"]),
                "elapsed_sec": round(elapsed, 2),
                "peak_vram_gb": round(peak_gb, 3),
                **{f"val_{k}": round(val_m[k], 6) for k in METRIC_NAMES},
                **{f"test_{k}": round(test_m[k], 6) for k in METRIC_NAMES},
            }
            esm150_rows.append(row)
            with open(esm150_jsonl, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(row) + "\n")
            safe_write_csv(pd.DataFrame(esm150_rows), esm150_csv)
            print(
                f"  [DONE] ESM-2 (150M) fold={fold} ({out['best_epoch']}) | "
                f"test_ACC={test_m['ACC']:.4f} test_AUPR={test_m['AUPR']:.4f} "
                f"test_AUC={test_m['AUC']:.4f} test_MCC={test_m['MCC']:.4f} | "
                f"time={elapsed:.2f}s peak_vram={peak_gb:.2f}GB",
                flush=True,
            )

    if not orig_results_csv.exists():
        raise FileNotFoundError(f"Original results CSV missing: {orig_results_csv}")
    orig_df = pd.read_csv(orig_results_csv)
    esm150_df = pd.read_csv(esm150_csv)

    assert len(orig_df) == 50 and orig_df.isna().sum().sum() == 0, (
        f"Unexpected original CSV shape/NaNs: {orig_df.shape}, NaNs={int(orig_df.isna().sum().sum())}"
    )
    assert len(esm150_df) == 5 and esm150_df.isna().sum().sum() == 0, (
        f"Unexpected ESM-2 (150M) CSV shape/NaNs: {esm150_df.shape}, NaNs={int(esm150_df.isna().sum().sum())}"
    )

    # Set A: 10-model fair same-backbone comparison (ESM-2 (150M) replaces ESM-2 (3B))
    fair_orig = orig_df[orig_df["model"] != "ESM-2"].copy()
    fair10_df = pd.concat([fair_orig[BASE_RESULT_COLS], esm150_df[BASE_RESULT_COLS]], ignore_index=True)
    fair_ord = {m: i for i, m in enumerate(FAIR10_ORDER)}
    fair10_df["_ord"] = fair10_df["model"].map(fair_ord).fillna(999)
    fair10_df = fair10_df.sort_values(["_ord", "fold"]).drop(columns=["_ord"]).reset_index(drop=True)
    fair10_csv = out_dir / "strict_comparison_fair10_results.csv"
    safe_write_csv(fair10_df, fair10_csv)
    generate_summary_bundle(
        fair10_csv,
        out_dir,
        FAIR10_ORDER,
        prefix="strict_comparison_fair10",
        caption_text=(
            "Strict unordered-pair-grouped five-fold comparison with held-out validation model selection "
            "(70\\% train / 10\\% validation / 20\\% sealed test) under a matched ESM-2 (150M, 640-D) "
            "sequence backbone. Results are reported as Mean$\\pm$Std across five folds."
        ),
        latex_label="tab:strict_comparison_fair10",
    )

    # Set B: 11-model full comparison including both ESM-2 (150M) and ESM-2 (3B)
    all11_orig = orig_df.copy()
    all11_orig["model"] = all11_orig["model"].replace({"ESM-2": "ESM-2 (3B)"})
    all11_df = pd.concat([all11_orig[BASE_RESULT_COLS], esm150_df[BASE_RESULT_COLS]], ignore_index=True)
    all11_ord = {m: i for i, m in enumerate(ALL11_ORDER)}
    all11_df["_ord"] = all11_df["model"].map(all11_ord).fillna(999)
    all11_df = all11_df.sort_values(["_ord", "fold"]).drop(columns=["_ord"]).reset_index(drop=True)
    all11_csv = out_dir / "strict_comparison_all11_results.csv"
    safe_write_csv(all11_df, all11_csv)
    generate_summary_bundle(
        all11_csv,
        out_dir,
        ALL11_ORDER,
        prefix="strict_comparison_all11",
        caption_text=(
            "Strict unordered-pair-grouped five-fold comparison with held-out validation model selection "
            "(70\\% train / 10\\% validation / 20\\% sealed test), including both same-backbone ESM-2 (150M) "
            "and larger-backbone ESM-2 (3B). Results are reported as Mean$\\pm$Std across five folds."
        ),
        latex_label="tab:strict_comparison_all11",
    )


if __name__ == "__main__":
    main()
