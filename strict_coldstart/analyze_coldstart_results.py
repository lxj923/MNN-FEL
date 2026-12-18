"""Aggregate MNN-FEL cold-start (Tasks 2 & 3) results, substitution controls, and figures.

Outputs written to `strict_coldstart/analysis/`:
  - `mnnfel_main_results.csv` / `.md` : Main Manuscript Table 4 (MNN-FEL rows) & Supp. Table 8
  - `controls.csv` / `.md`            : Main Manuscript Table 5 (6 substitution strategies)
  - `contrasts.csv`                   : Paired fold differences (Matched - reference) & exact Wilcoxon p-values
  - `interaction.csv`                 : 2x2 protein-assignment x norm-scale difference-of-differences
  - `validation_scale.csv` / `.md`    : Supp. Section 5.3 validation alpha sensitivity table
  - `selection.csv`                   : Selected epoch, validation AUPR, and training PPI L2 norm S per fold
  - `folds.csv` & `replicates.csv`    : Per-fold and per-permutation metrics
  - `pairing_and_scale.pdf` / `.png`  : Supplementary Fig. 5
  - `validation_scale.pdf` / `.png`   : Supplementary Fig. 6
  - `audit.json`                      : Split, mapping, and independent rank-metric verification record
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import matthews_corrcoef

from generate_coldstart_splits import (
    ALPHAS,
    LOG,
    MET,
    MODEL,
    N_FOLDS,
    REPEATS,
    RES,
    ROOT,
    SPLIT,
    TASKS,
    getfold,
    log,
    metrics,
    save_json,
    sha,
    verify_contract,
)

OUT = ROOT / "analysis"
CONTROLS = ["Zero", "Mean", "Permuted", "PermutedUnit", "Unit", "Matched"]
GRID = ["val_Unit"] + [f"val_{a}" for a in ALPHAS]


def rank_measures(y: np.ndarray, x: np.ndarray):
    """Independent rank-sum ROC-AUC and exact trapezoidal PR-AUPR cross-check."""
    npos = int(y.sum())
    nneg = len(y) - npos
    ranks = rankdata(x)
    auc = float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))

    order = np.argsort(-x)
    ends = np.r_[np.where(np.diff(x[order]) != 0)[0], len(y) - 1]
    tp = y[order].cumsum()[ends]
    precision = np.r_[1.0, tp / (ends + 1)]
    recall = np.r_[0.0, tp / npos]
    area = float(((precision[1:] + precision[:-1]) * 0.5 * np.diff(recall)).sum())
    return auc, area


def file_for(name: str, i: int):
    suffix = "_val" if name.startswith("val_") else ""
    return RES / name / f"{i}{suffix}.npz"


def load_scores(name: str, i: int):
    p = file_for(name, i)
    meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["split_sha"] == sha(SPLIT / f"{i}.npz")
    assert meta["prediction_sha"] == sha(p)
    with np.load(p) as archive:
        preds = {k: archive[k] for k in archive.files}
    assert set(preds.keys()) == set(TASKS)
    return preds, meta


def rows_for(name: str, i: int, parts: dict):
    validation = name.startswith("val_")
    preds, _ = load_scores(name, i)
    rows = []
    for t in TASKS:
        block = parts[("v" if validation else "") + t]
        y = block[:, 2]
        probabilities = np.atleast_2d(preds[t])
        expected_reps = REPEATS if name.startswith("Permuted") else 1
        assert probabilities.shape == (expected_reps, len(y))
        for rep, x in enumerate(probabilities):
            z = x >= 0.5
            m = metrics(y, x)
            assert abs(matthews_corrcoef(y, z) - m["MCC"]) < 1e-9
            tp = int(y[z].sum())
            tn = int((1 - y[~z]).sum())
            assert abs((tp + tn) / len(y) - m["ACC"]) < 1e-8
            auc_chk, aupr_chk = rank_measures(y, x)
            assert abs(m["AUC"] - auc_chk) < 1e-9 and abs(m["AUPR"] - aupr_chk) < 1e-9
            rows.append(
                dict(
                    fold=i,
                    task=t,
                    strategy=name,
                    rep=rep,
                    n=len(y),
                    TP=tp,
                    TN=tn,
                    FN=int(y.sum() - tp),
                    FP=int((1 - y).sum() - tn),
                    distinct=len(np.unique(x)),
                    **m,
                )
            )
    return rows


def audit(available_names):
    verify_contract()
    current = {t: [] for t in TASKS}
    norms = []

    for i in range(N_FOLDS):
        p = getfold(i, test=True)
        active = set(np.unique(p["train"][:, :2]))
        assert active == set(p["known"])
        assert not active.intersection(p["val"]) and not active.intersection(p["test"])
        assert not set(p["val"]).intersection(p["test"])
        training_pairs = set(map(tuple, p["train"][:, :2]))
        for key in ("vT2", "vT3", "T2", "T3"):
            assert not training_pairs.intersection(map(tuple, p[key][:, :2]))

        for t in TASKS:
            current[t].extend(map(tuple, p[t]))

        map_file = RES / f"mapping_{i}.npz"
        if map_file.is_file():
            m = dict(np.load(map_file))
            assert np.array_equal(m["new"], p["test"])
            assert np.isin(m["neighbors"], p["known"]).all()
            assert m["neighbors"].shape == (len(p["test"]), 20)
            assert np.allclose(m["weights"].sum(1), 1.0, atol=1e-5)
            assert len(m["permutations"]) == REPEATS
            for order in m["permutations"]:
                assert np.all(order != np.arange(len(order)))
                assert np.all(np.sort(order) == np.arange(len(order)))

        refs = [
            json.loads(file_for(name, i).with_suffix(".json").read_text(encoding="utf-8"))
            for name in available_names
        ]
        assert len(set(z["mean_norm"] for z in refs)) == 1
        assert len(set(z["sha"] for z in refs)) == 1

        marker_path = MODEL / f"MNN_{i}.json"
        hist_path = LOG / f"MNN_{i}.csv"
        if marker_path.is_file() and hist_path.is_file():
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            trainhist = pd.read_csv(hist_path)
            assert marker["best"] == int(trainhist.val_aupr.idxmax()) + 1
            if (MODEL / f"MNN_{i}.pt").is_file():
                assert sha(MODEL / f"MNN_{i}.pt") == marker["sha"] == refs[0]["sha"]
            epoch_num = marker["best"]
            val_aupr = marker["value"]
        else:
            epoch_num = refs[0].get("best", -1)
            val_aupr = refs[0].get("value", float("nan"))

        norms.append(
            dict(
                fold=i,
                epoch=epoch_num,
                val_aupr=val_aupr,
                training_scale=refs[0]["mean_norm"],
            )
        )

    assert not (set(current["T2"]) & set(current["T3"]))
    pd.DataFrame(norms).to_csv(OUT / "selection.csv", index=False)


def summary(df: pd.DataFrame, order, stem: str, label_map=None) -> str:
    g = df[df.strategy.isin(order)].groupby(["task", "strategy"])[MET]
    assert (g.size() == N_FOLDS).all() and len(g) == len(TASKS) * len(order)
    out = g.agg(["mean", "std"])
    out.columns = ["_".join(p) for p in out.columns]
    out = out.reindex(pd.MultiIndex.from_product([TASKS, order], names=["task", "strategy"])).reset_index()
    if label_map:
        out["strategy"] = out["strategy"].replace(label_map)
    out.to_csv(OUT / f"{stem}.csv", index=False)

    text = [
        "| Task | Model / strategy | " + " | ".join(MET) + " |",
        "|---|---|" + "---:|" * len(MET),
    ]
    for _, d in out.iterrows():
        text.append(
            "| "
            + d.task
            + " | "
            + str(d.strategy)
            + " | "
            + " | ".join(f'{d[m + "_mean"]:.4f} ± {d[m + "_std"]:.4f}' for m in MET)
            + " |"
        )
    md_str = "\n".join(text) + "\n"
    (OUT / f"{stem}.md").write_text(md_str, encoding="utf-8")
    return md_str


def contrast_and_interaction(fold_df: pd.DataFrame) -> None:
    rows = []
    for t in TASKS:
        current = fold_df[fold_df.task == t].set_index(["strategy", "fold"]).sort_index()
        for other in CONTROLS[:-1]:
            if other not in current.index.get_level_values(0):
                continue
            d = current.loc["Matched", MET] - current.loc[other, MET]
            for m in MET:
                x = d[m].to_numpy()
                nz = np.round(x, 12)
                nz = nz[nz != 0]
                p_one = (
                    float(wilcoxon(nz, alternative="greater", method="exact").pvalue)
                    if len(nz)
                    else 1.0
                )
                p_two = float(wilcoxon(nz, method="exact").pvalue) if len(nz) else 1.0
                rows.append(
                    dict(
                        task=t,
                        reference=other,
                        metric=m,
                        mean_delta=float(x.mean()),
                        std_delta=float(x.std(ddof=1)),
                        wins=int((x > 0).sum()),
                        ties=int((x == 0).sum()),
                        min_delta=float(x.min()),
                        max_delta=float(x.max()),
                        p_one_sided=p_one,
                        p_two_sided=p_two,
                        **{f"fold{i}": float(value) for i, value in enumerate(x)},
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "contrasts.csv", index=False)

    needed = {"Unit", "PermutedUnit", "Matched", "Permuted"}
    if needed.issubset(set(fold_df.strategy)):
        interactions = []
        for i in range(N_FOLDS):
            for t in TASKS:
                g = fold_df[(fold_df.fold == i) & (fold_df.task == t)].set_index("strategy")[MET]
                for metric in MET:
                    d = g[metric]
                    unit = float(d["Unit"] - d["PermutedUnit"])
                    scaled = float(d["Matched"] - d["Permuted"])
                    interactions.append(
                        dict(
                            fold=i,
                            task=t,
                            metric=metric,
                            unit_pairing=unit,
                            matched_pairing=scaled,
                            scale_correct=float(d["Matched"] - d["Unit"]),
                            scale_permuted=float(d["Permuted"] - d["PermutedUnit"]),
                            difference_of_differences=scaled - unit,
                        )
                    )
        pd.DataFrame(interactions).to_csv(OUT / "interaction.csv", index=False)


def plot_validation_scale(fold_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 4.25), sharey=True)
    for ax, t, title in zip(axes, TASKS, ["Task 2   Known–New", "Task 3   New–New"]):
        subset = fold_df[(fold_df.task == t) & (fold_df.strategy.isin(GRID[1:]))]
        g = subset.groupby("strategy")[["AUC", "AUPR", "MCC"]]
        avg = g.mean().loc[GRID[1:]]
        std = g.std().loc[GRID[1:]]
        ax.grid(axis="y", lw=0.6, c="#dce1e6")
        ax.axvline(1.0, color="#667586", linestyle=":", lw=1.3)
        for metric, col, sym in zip(avg.columns, ["#244b8e", "#008472", "#c45921"], ["o", "s", "^"]):
            vals = avg[metric].values
            sd = std[metric].values
            ax.fill_between(ALPHAS, vals - sd, vals + sd, color=col, alpha=0.11, lw=0)
            ax.plot(ALPHAS, vals, c=col, marker=sym, markersize=4.6, lw=1.8, label=metric)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks(ALPHAS, labels=[f"{v:g}" for v in ALPHAS])
        ax.set_xlabel("Training norm multiplier α")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.set_ylim(-0.1, 1.01)
    axes[0].set_ylabel("Validation score")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False)
    fig.text(
        0.5,
        0.015,
        "Bands show ±1 SD across five folds. Dotted line marks the fixed multiplier α = 1.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(OUT / "validation_scale.png", dpi=220)
    fig.savefig(OUT / "validation_scale.pdf")
    plt.close(fig)


def plot_pairing_and_scale(fold_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True)
    for ax, t, title in zip(axes, TASKS, ["Task 2   Known–New", "Task 3   New–New"]):
        tab = fold_df[fold_df.task == t].pivot(index="fold", columns="strategy", values="AUPR")
        for label, keys, col, mark in [
            ("Correct assignment", ["Unit", "Matched"], "#007a70", "o"),
            ("Permuted assignment", ["PermutedUnit", "Permuted"], "#aa4c1c", "s"),
        ]:
            a = tab[keys].values
            avg = a.mean(0)
            ax.plot([0, 1], a.T, color=col, alpha=0.23, lw=1.05)
            ax.plot([0, 1], avg, c=col, marker=mark, label=label, lw=2.5, markersize=6)
            for idx, x in enumerate(avg):
                ax.annotate(
                    f"{x:.4f}",
                    (idx, x),
                    xytext=(-7 if idx == 0 else 7, 0),
                    textcoords="offset points",
                    va="center",
                    ha="right" if idx == 0 else "left",
                    fontsize=10,
                    fontweight="bold",
                    color=col,
                )
        ax.set_xlim(-0.4, 1.4)
        ax.set_ylim(0.44, 0.92)
        ax.set_xticks([0, 1], labels=["Unit norm", "Matched norm"])
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.grid(axis="y", lw=0.5, c="#d8dee2")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Test AUPR")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.text(
        0.5,
        0.02,
        "Thin lines show individual folds. Each permutation score is the mean of 20 repeats within a fold.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(OUT / "pairing_and_scale.png", dpi=190)
    fig.savefig(OUT / "pairing_and_scale.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize MNN-FEL cold-start results & controls.")
    parser.add_argument(
        "--partial",
        action="store_true",
        help="Allow summarizing when only `test` or only `sweep` outputs are present.",
    )
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(CONTROLS + GRID))
    incomplete = [
        k for k in names if not all(file_for(k, i).with_suffix(".json").is_file() for i in range(N_FOLDS))
    ]
    if incomplete and not args.partial:
        raise FileNotFoundError(
            f"Missing 5-fold prediction outputs for: {incomplete}. "
            "Run `python strict_coldstart/run_coldstart_mnnfel.py all` first (or pass --partial)."
        )
    available = [k for k in names if k not in incomplete]
    if not available:
        raise FileNotFoundError("No completed cold-start prediction files found under results/.")

    audit(available)

    allrows = []
    for i in range(N_FOLDS):
        part = getfold(i, test=True)
        for name in available:
            allrows.extend(rows_for(name, i, part))

    raw = pd.DataFrame(allrows)
    raw.to_csv(OUT / "replicates.csv", index=False)
    fold_df = (
        raw.groupby(["task", "strategy", "fold"], as_index=False)
        .mean(numeric_only=True)
        .drop(columns=["rep"])
    )
    fold_df.to_csv(OUT / "folds.csv", index=False)

    if "Matched" in available:
        main_md = summary(fold_df, ["Matched"], "mnnfel_main_results", {"Matched": "MNN-FEL"})
        print("\n=== MNN-FEL Cold-Start Test Results (Main Table 4 & Supp. Table 8) ===")
        print(main_md)

    if all(k in available for k in CONTROLS):
        ctrl_md = summary(fold_df, CONTROLS, "controls")
        contrast_and_interaction(fold_df)
        plot_pairing_and_scale(fold_df)
        print("=== MNN-FEL Cold-Start Substitution Inference Controls (Main Table 5) ===")
        print(ctrl_md)

    if all(k in available for k in GRID):
        summary(fold_df, GRID, "validation_scale")
        plot_validation_scale(fold_df)

    save_json(
        OUT / "audit.json",
        dict(
            verified_replicate_evaluations=len(raw),
            available_strategies=available,
            incomplete_strategies=incomplete,
            contract_sha=sha(ROOT / "frozen.json"),
            outputs={p.name: sha(p) for p in sorted(OUT.glob("*.csv"))},
        ),
    )
    log(f"Analysis complete. Verified {len(raw)} metric evaluations -> {OUT}")


if __name__ == "__main__":
    main()
