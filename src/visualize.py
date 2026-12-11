"""
The six required charts: baseline (iteration 1) against a fine-tuned iteration.

    python src/visualize.py                 # the best kept iteration (highest eval Cohen's d)
    python src/visualize.py --iteration 3   # a specific iteration

Writes PNGs to reports/charts/.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

import config  # noqa: E402
import embedding as emb  # noqa: E402
from evaluate import HEADLINE, BASE_CATEGORIES_FOR_CHART  # noqa: E402
from logging_setup import get_logger  # noqa: E402

PALETTE = sns.color_palette("Set2")
LABEL_COLORS = {"Compatible": PALETTE[0], "Incompatible": PALETTE[1]}
MODEL_COLORS = {"baseline": PALETTE[2], "fine-tuned": PALETTE[0]}
HIGHLIGHT = "#0b2a6f"  # dark navy: the final iteration in the training-loss chart
BETTER, WORSE = sns.color_palette("tab10")[0], sns.color_palette("tab10")[1]  # blue / orange: colourblind-safe
LOWER_IS_BETTER = {"false_positive_rate", "incompatible_mean_similarity"}
NICE = {"margin": "Margin", "effect_size": "Effect size (d)", "false_positive_rate": "False positive rate",
        "cluster_purity": "Cluster purity", "compatible_mean_similarity": "Compatible mean sim.",
        "incompatible_mean_similarity": "Incompatible mean sim.", "auc_roc": "AUC-ROC"}


def style() -> None:
    sns.set_theme(style="whitegrid", palette="Set2", rc={
        "font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11, "xtick.labelsize": 10,
        "ytick.labelsize": 10, "legend.fontsize": 10, "figure.titlesize": 14, "grid.alpha": 0.6})


def load_reports() -> tuple[dict, dict[int, dict]]:
    base = json.loads((config.REPORTS_DIR / "base_metrics.json").read_text(encoding="utf-8"))
    tuned = {}
    for p in config.REPORTS_DIR.glob("metrics_*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        tuned[r["iteration"]] = r
    return base, dict(sorted(tuned.items()))


def pick_iteration(tuned: dict[int, dict], requested: Optional[int]) -> int:
    if requested is not None:
        if requested not in tuned:
            raise SystemExit(f"No reports/metrics_{requested}.json")
        return requested
    if not tuned:
        raise SystemExit("No fine-tuned iterations yet; run `python src/train.py` first.")
    pool = {n: r for n, r in tuned.items() if r.get("keep")} or tuned
    return max(pool, key=lambda n: pool[n]["effect_size"] if pool[n]["effect_size"] is not None else -np.inf)


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(Pair=np.where(df["label"] == 1, "Compatible", "Incompatible"))


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def similarity_distributions(sims: dict[str, pd.DataFrame], reports: dict[str, dict], out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    bins = np.linspace(min(-0.2, min(d["similarity"].min() for d in sims.values())), 1.0, 41)
    for ax, (name, df) in zip(axes, sims.items()):
        sns.histplot(_labelled(df), x="similarity", hue="Pair", bins=bins, stat="density", common_norm=False,
                     element="step", alpha=0.45, palette=LABEL_COLORS, ax=ax)
        ax.axvline(config.SIMILARITY_THRESHOLD, color="0.25", ls="--", lw=1.2)
        ax.text(config.SIMILARITY_THRESHOLD, 0.5, f" threshold {config.SIMILARITY_THRESHOLD} ", rotation=90,
                ha="right", va="center", fontsize=10, color="0.25", transform=ax.get_xaxis_transform())
        sns.move_legend(ax, "upper left", title=None)
        r = reports[name]
        ax.set_title(f"{name}\nmargin {r['margin']:+.3f}, d = {r['effect_size']:+.2f}, FPR {r['false_positive_rate']:.2f}")
        ax.set_xlabel("Cosine similarity between the two statements")
        ax.set_ylabel("Density (each label scaled separately)")
    fig.suptitle("Cosine Similarity Distribution: Compatible vs Incompatible Eval Pairs, Before and After Fine-Tuning", y=1.03)
    return _save(fig, out)


def pair_vectors(path: Path) -> np.ndarray:
    """u⊙v for each eval pair: its components add up to the pair's cosine similarity."""
    enc = emb.load_embeddings(path)["eval"]
    return enc.embeddings[enc.idx_1] * enc.embeddings[enc.idx_2]


def umap_projections(vectors: dict[str, np.ndarray], labels: np.ndarray, out: Path) -> Path:
    import umap

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (name, X) in zip(axes, vectors.items()):
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=config.SEED, compatibility_layout=True,
                       n_jobs=1).fit_transform(X)
        order = np.random.default_rng(config.SEED).permutation(len(labels))  # neither colour hides the other
        colors = [LABEL_COLORS["Compatible" if labels[i] == 1 else "Incompatible"] for i in order]
        ax.scatter(xy[order, 0], xy[order, 1], s=8, alpha=0.6, c=colors)
        for lab, text in ((1, "Compatible"), (0, "Incompatible")):
            ax.scatter([], [], s=8, color=LABEL_COLORS[text], label=f"{text} (n={(labels == lab).sum()})")
        ax.set_title(f"{name}")
        ax.set_xlabel("UMAP dimension 1")
        ax.set_ylabel("UMAP dimension 2")
        ax.legend(loc="best", markerscale=2)
    fig.suptitle("UMAP of Eval Pairs (element-wise product of the two statement embeddings), Coloured by Compatibility Label")
    return _save(fig, out)


def category_effect_sizes(base: dict, tuned: dict, tuned_name: str, out: Path) -> Path:
    rows = []
    for name, r in (("baseline", base), (tuned_name, tuned)):
        for c in BASE_CATEGORIES_FOR_CHART:
            d = r["eval"]["by_category"].get(c, {}).get("effect_size")
            label = c + ("\n(vs all compatible)" if c == "dealbreakers" else "")
            rows.append({"Category": label, "Model": name, "d": d})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(df, x="Category", y="d", hue="Model", palette=[MODEL_COLORS["baseline"], MODEL_COLORS["fine-tuned"]], ax=ax)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%+.2f", fontsize=10, padding=2)
    ax.axhline(0, color="0.2", lw=1)
    ax.axhline(config.TARGETS["effect_size"][1], color="0.4", ls=":", lw=1.2, label="target d = 0.50")
    ax.set_ylabel("Cohen's d (compatible vs incompatible)")
    ax.set_xlabel("Preference category")
    ax.set_title("Effect Size (Cohen's d) per Preference Category: Baseline vs Fine-Tuned")
    ax.legend(loc="best")
    return _save(fig, out)


def roc_curves(sims: dict[str, pd.DataFrame], reports: dict[str, dict], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for (name, df), color in zip(sims.items(), (MODEL_COLORS["baseline"], MODEL_COLORS["fine-tuned"])):
        fpr, tpr, _ = roc_curve(df["label"], df["similarity"])
        ax.plot(fpr, tpr, lw=2.2, color=color, label=f"{name} (AUC = {reports[name]['auc_roc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="0.5", lw=1, label="chance (AUC = 0.500)")
    ax.set_xlabel("False positive rate (incompatible pairs called compatible)")
    ax.set_ylabel("True positive rate (compatible pairs found)")
    ax.set_title("ROC Curves: Ranking Eval Pairs by Cosine Similarity")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    return _save(fig, out)


def training_loss(tuned: dict[int, dict], out: Path, highlight: Optional[int] = None) -> Path:
    """`highlight`: the charted (final) iteration, drawn in dark navy on top of the others. Iterations share
    a seed, so their curves coincide until they diverge; without this the last one drawn hides the rest."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    others = iter(c for i, c in enumerate(sns.color_palette("tab10", 10)) if i != 0)  # skip tab10 blue
    for n, r in tuned.items():
        top = n == highlight
        color = HIGHLIGHT if top else next(others)
        z = 3 if top else 2
        t = r["training"]
        steps = np.array(t["step_losses"])
        if len(steps):
            x = np.arange(1, len(steps) + 1) / t["steps_per_epoch"]
            window = max(1, t["steps_per_epoch"] // 20)
            smooth = pd.Series(steps).rolling(window, min_periods=1).mean()
            ax.plot(x, smooth, color=color, alpha=0.45 if top else 0.25, lw=1, zorder=z)
        epochs = np.arange(1, len(t["epoch_losses"]) + 1)
        s = t["settings"]
        ax.plot(epochs, t["epoch_losses"], marker="o", lw=3.2 if top else 2, ms=8 if top else 6, color=color,
                zorder=z + 2,
                label=f"iteration {n}: {s['epochs']} ep, batch {s['batch_size']}, lr {s['learning_rate']:g}"
                      + (f", warmup {s['warmup_ratio']:g}" if s["warmup_ratio"] else "") + (" (final)" if top else ""))
    ax.set_xlabel("Epoch (faint line: smoothed per-step loss)")
    ax.set_ylabel("Mean training loss (CosineSimilarityLoss, MSE)")
    ax.set_title("Training Loss per Epoch for Each Fine-Tuning Iteration")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    return _save(fig, out)


def improvement_delta(base: dict, tuned: dict, tuned_name: str, out: Path) -> Path:
    keys = [k for k in HEADLINE if base.get(k) is not None and tuned.get(k) is not None]
    deltas = [tuned[k] - base[k] for k in keys]
    better = [(d < 0) if k in LOWER_IS_BETTER else (d > 0) for k, d in zip(keys, deltas)]
    labels = [f"{NICE[k]}\n({'lower' if k in LOWER_IS_BETTER else 'higher'} is better)" for k in keys]
    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(labels, deltas, color=[BETTER if b else WORSE for b in better])
    ax.bar_label(bars, labels=[f"{d:+.3f}" for d in deltas], padding=3, fontsize=10)
    ax.axvline(0, color="0.15", lw=1.4)
    ax.invert_yaxis()
    lim = max(abs(d) for d in deltas) * 1.25 or 1
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"Change ({tuned_name} − baseline)")
    ax.set_title(f"Improvement from Fine-Tuning: Change in Each Core Metric ({tuned_name} − Baseline)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BETTER, label="improved"), Patch(color=WORSE, label="got worse")], loc="lower right")
    return _save(fig, out)


def run(iteration: Optional[int] = None) -> list[Path]:
    style()
    logger = get_logger()
    base, tuned = load_reports()
    n = pick_iteration(tuned, iteration)
    name = f"fine-tuned (iteration {n})"
    logger.info("Charts: baseline (iteration %d) vs %s", base["iteration"], name)
    sims = {"baseline": pd.read_csv(config.REPORTS_DIR / f"similarities_{base['iteration']}.csv"),
            name: pd.read_csv(config.REPORTS_DIR / f"similarities_{n}.csv")}
    reports = {"baseline": base, name: tuned[n]}
    vectors = {"baseline": pair_vectors(config.EMBEDDINGS_DIR / f"embeddings_{base['iteration']}.npz"),
               name: pair_vectors(config.EMBEDDINGS_DIR / f"embeddings_{n}.npz")}
    out = config.CHARTS_DIR
    written = [
        similarity_distributions(sims, reports, out / "similarity_distributions.png"),
        umap_projections(vectors, sims[name]["label"].to_numpy(), out / "umap_projections.png"),
        category_effect_sizes(base, tuned[n], name, out / "category_effect_sizes.png"),
        roc_curves(sims, reports, out / "roc_curves.png"),
        training_loss(tuned, out / "training_loss.png", highlight=n),
        improvement_delta(base, tuned[n], name, out / "improvement_delta.png"),
    ]
    for p in written:
        logger.info("Wrote %s", p.relative_to(config.PROJECT_ROOT))
    return written


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Before/after charts")
    parser.add_argument("--iteration", type=int, help="fine-tuned iteration to chart (default: best kept)")
    args = parser.parse_args(argv)
    run(args.iteration)
    return 0


if __name__ == "__main__":
    sys.exit(main())
