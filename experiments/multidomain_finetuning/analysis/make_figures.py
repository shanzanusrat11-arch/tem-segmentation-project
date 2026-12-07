import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

EXP = Path(__file__).resolve().parents[1]
ANALYSIS = EXP / "analysis"
OUT = ANALYSIS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

DOMAINS = ["EMPS", "HRTEM", "Co3O4"]
DOMAIN_LABELS = ["EMPS", "HRTEM", r"Co$_3$O$_4$"]

MODELS = ["A", "B", "C", "D"]
DINO = EXP.parent / "dinov2_segmentation"

LABELS = {
    "A": "A: Original",
    "B": "B: EMPS-only",
    "C": "C: Multi-domain",
    "D": "D: DINOv2",
    "background": "All-background",
    "otsu": "Otsu",
    "identity": "GT identity",
}

COLORS = {
    "A": "#4477AA",
    "B": "#EE7733",
    "C": "#228833",
    "background": "#999999",
    "otsu": "#777777",
    "D": "#AA3377",
    "identity": "#BBBBBB",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
    "axes.axisbelow": True,
})

def load(path):
    return json.loads(path.read_text())

stats = load(ANALYSIS / "descriptive_statistics.json")
paired = load(ANALYSIS / "paired_comparisons.json")
uncertainty = load(ANALYSIS / "uncertainty_analysis.json")

rows = load(EXP / "evaluation/full/image_results.json")

rows += load(DINO / "evaluation/full/image_results.json")
assert len(rows) == 1575

index = {
    (r["method"], r["image_id"]): r
    for r in rows
}

assert len(index) == 1575

runs = {
    "B": "full_emps_control",
    "C": "full",
}

history = {
    m: load(EXP / "runs" / run / "history.json")
    for m, run in runs.items()
}

summaries = {
    m: load(EXP / "runs" / run / "summary.json")
    for m, run in runs.items()
}

history["D"] = load(DINO / "runs/full/history.json")
summaries["D"] = load(DINO / "runs/full/summary.json")

for m in ("B", "C", "D"):
    assert [r["epoch"] for r in history[m]] == list(
        range(1, 101)
    )

generated = []

def save(fig, name):
    fig.tight_layout()

    for extension in ("png", "svg"):
        path = OUT / f"{name}.{extension}"
        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        assert path.stat().st_size > 0

    plt.close(fig)
    generated.append(name)
    print("Generated:", name)

def grid(ax):
    ax.grid(axis="y", alpha=0.2)

def panel(ax, letter):
    ax.text(
        -0.12, 1.05, letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=12,
    )

def selected(method, domain):
    return [
        r for r in rows
        if r["method"] == method
        and r["dataset"] == domain
    ]

def values(method, domain, metric):
    return [
        r[metric]
        for r in selected(method, domain)
        if r[metric] is not None
    ]

def average(method, domain, metric):
    return stats[method]["domains"][domain][metric]["mean"]

x = np.arange(len(DOMAINS))
w = 0.19

# Figure 01: Dataset-specific Dice and IoU

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, metric, letter in zip(
    axes, ["dice", "iou"], ["(a)", "(b)"]
):
    for j, m in enumerate(MODELS):
        scores = [
            average(m, d, metric) for d in DOMAINS
        ]

        bars = ax.bar(
            x + (j - 1.5) * w,
            scores,
            width=w,
            color=COLORS[m],
            label=LABELS[m],
        )

        ax.bar_label(
            bars, fmt="%.3f",
            padding=2, fontsize=7
        )

    ax.set_xticks(x, DOMAIN_LABELS)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel(metric.upper() if metric == "iou" else "Dice")
    grid(ax)
    panel(ax, letter)

axes[0].legend(loc="lower right", fontsize=8)

save(fig, "fig01_domain_performance")


# Figure 02: Domain-balanced performance

methods = ["background", "otsu", "A", "B", "C", "D", "identity"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

for ax, metric, letter in zip(
    axes, ["dice", "iou"], ["(a)", "(b)"]
):
    bars = ax.bar(
        range(len(methods)),
        [stats[m]["macro_" + metric] for m in methods],
        color=[COLORS[m] for m in methods],
    )

    bars[-1].set_hatch("//")

    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)

    ax.set_xticks(
        range(len(methods)),
        [LABELS[m] for m in methods],
        rotation=35,
        ha="right",
    )

    ax.set_ylim(0, 1.12)
    ax.set_ylabel(
        "Macro IoU" if metric == "iou" else "Macro Dice"
    )

    grid(ax)
    panel(ax, letter)

fig.suptitle(
    "Domain-balanced performance "
    "(GT identity is a sanity check)"
)

save(fig, "fig02_macro_performance")


# Figure 03: Dice distributions

fig, axes = plt.subplots(
    1, 3, figsize=(11, 4), sharey=True
)

rng = np.random.default_rng(42)

for i, (ax, domain) in enumerate(zip(axes, DOMAINS)):
    data = [values(m, domain, "dice") for m in MODELS]

    bp = ax.boxplot(
        data,
        patch_artist=True,
        showfliers=False,
        widths=0.5,
        medianprops={"color": "black"},
    )

    for box, m in zip(bp["boxes"], MODELS):
        box.set_facecolor(COLORS[m])
        box.set_alpha(0.55)

    for j, (m, v) in enumerate(zip(MODELS, data)):
        jitter = rng.uniform(-0.13, 0.13, len(v))

        ax.scatter(
            j + 1 + jitter, v,
            color=COLORS[m],
            s=9, alpha=0.4,
            linewidths=0,
        )

    ax.set_xticks(range(1, 5), MODELS)
    ax.set_xlabel("Model")
    ax.set_title(DOMAIN_LABELS[i])
    ax.set_ylim(-0.03, 1.03)
    grid(ax)
    panel(ax, f"({chr(97+i)})")

axes[0].set_ylabel("Record-level Dice")

save(fig, "fig03_dice_distributions")


# Figure 04: Paired differences

comparisons = [
    ("B", "A"),
    ("C", "A"),
    ("C", "B"),
    ("D", "A"),
    ("D", "B"),
    ("D", "C"),
]

fig, axes = plt.subplots(
    1, 3, figsize=(11, 4), sharey=True
)

for i, (ax, domain) in enumerate(zip(axes, DOMAINS)):
    differences = []

    for newer, older in comparisons:
        differences.append([
            r["dice"] - index[
                (older, r["image_id"])
            ]["dice"]
            for r in selected(newer, domain)
        ])

    bp = ax.boxplot(
        differences,
        patch_artist=True,
        showfliers=False,
        widths=0.5,
        medianprops={"color": "black"},
    )

    for box, color in zip(
        bp["boxes"],
        [COLORS["B"], COLORS["C"], "#66CCAA", COLORS["D"], "#CC6677", "#882255"]
    ):
        box.set_facecolor(color)
        box.set_alpha(0.55)

    for j, v in enumerate(differences):
        jitter = rng.uniform(-0.12, 0.12, len(v))

        ax.scatter(
            j + 1 + jitter, v,
            s=9, alpha=0.35,
            color="#333333",
            linewidths=0,
        )

        ax.scatter(
            j + 1, np.mean(v),
            marker="D", s=30,
            color="black",
            zorder=5,
        )

    ax.axhline(0, color="black", linestyle="--", lw=1)
    ax.set_xticks(range(1, 7), [f"{a}-{b}" for a,b in comparisons], rotation=35)
    ax.set_title(DOMAIN_LABELS[i])
    grid(ax)
    panel(ax, f"({chr(97+i)})")

axes[0].set_ylabel("Paired difference in Dice")

fig.suptitle("Paired record-level differences (diamonds: means)")

save(fig, "fig04_paired_dice")


# Figure 05: Precision and recall

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for ax, metric, letter in zip(
    axes, ["precision", "recall"], ["(a)", "(b)"]
):
    for j, m in enumerate(MODELS):
        scores = [
            average(m, d, metric) for d in DOMAINS
        ]

        bars = ax.bar(
            x + (j - 1.5) * w,
            scores,
            width=w,
            color=COLORS[m],
            label=LABELS[m],
        )

        for bar, d, score in zip(bars, DOMAINS, scores):
            n = stats[m]["domains"][d][metric]["n"]

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.015,
                f"n={n}",
                ha="center",
                fontsize=6,
            )

    ax.set_xticks(x, DOMAIN_LABELS)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Mean " + metric)
    grid(ax)
    panel(ax, letter)

axes[0].legend()

fig.suptitle(
    "Mean over records with defined metrics"
)

save(fig, "fig05_precision_recall")


# Figure 06: Row-normalized confusion matrices

fig, axes = plt.subplots(
    3, 4, figsize=(12, 8),
    layout="constrained"
)

for i, domain in enumerate(DOMAINS):
    for j, m in enumerate(MODELS):
        ax = axes[i, j]

        matrix = np.array(
            stats[m]["domains"][domain]
            ["confusion"]["row_normalized"],
            dtype=float,
        )

        im = ax.imshow(
            matrix,
            cmap="Blues",
            vmin=0, vmax=1,
        )

        for r in range(2):
            for c in range(2):
                v = matrix[r, c]

                ax.text(
                    c, r,
                    f"{v*100:.1f}%",
                    ha="center", va="center",
                    color="white" if v > 0.55 else "black",
                    fontsize=10,
                )

        ax.set_xticks([0, 1], ["BG", "FG"])
        ax.set_yticks([0, 1], ["BG", "FG"])

        if i == 0:
            ax.set_title(LABELS[m])

        if j == 0:
            ax.set_ylabel(
                DOMAIN_LABELS[i] + "\nTrue class"
            )

        if i == 2:
            ax.set_xlabel("Predicted class")

fig.colorbar(
    im, ax=axes.ravel().tolist(),
    shrink=0.75,
    label="Fraction of true class",
)

fig.suptitle("Pooled pixel confusion matrices")

for ext in ("png", "svg"):
    fig.savefig(
        OUT / f"fig06_confusion_matrices.{ext}",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

plt.close(fig)
generated.append("fig06_confusion_matrices")
print("Generated: fig06_confusion_matrices")


# Figure 07: Foreground prediction bias

fig, ax = plt.subplots(figsize=(8, 4.5))

foreground_methods = ["GT", "A", "B", "C", "D"]

for j, m in enumerate(foreground_methods):
    if m == "GT":
        scores = [
            average("A", d, "true_foreground")
            for d in DOMAINS
        ]
        color = "#777777"
        label = "Ground truth"
    else:
        scores = [
            average(m, d, "predicted_foreground")
            for d in DOMAINS
        ]
        color = COLORS[m]
        label = LABELS[m]

    bars = ax.bar(
        x + (j - 2) * 0.16,
        scores,
        width=0.16,
        color=color,
        label=label,
    )

    ax.bar_label(
        bars, fmt="%.3f",
        fontsize=7, padding=2
    )

ax.set_xticks(x, DOMAIN_LABELS)
ax.set_ylim(0, 1)
ax.set_ylabel("Mean foreground fraction")
ax.legend(ncol=2)
grid(ax)

save(fig, "fig07_foreground_bias")


# Figure 08: Training and validation learning curves

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

for m in ("B", "C", "D"):
    epochs = [r["epoch"] for r in history[m]]

    axes[0].plot(
        epochs,
        [r["train_loss"] for r in history[m]],
        color=COLORS[m],
        label=LABELS[m],
        lw=1.5,
    )

    axes[1].plot(
        epochs,
        [r["validation_macro_dice"] for r in history[m]],
        color=COLORS[m],
        label=LABELS[m],
        lw=1.5,
    )

    best = summaries[m]

    axes[1].scatter(
        best["best_epoch"],
        best["best_macro_dice"],
        color=COLORS[m],
        edgecolor="black",
        marker="*",
        s=100,
        zorder=5,
    )

axes[1].axhline(
    summaries["C"]["baseline_macro_dice"],
    color=COLORS["A"],
    linestyle="--",
    label="Original model",
)

for i, ax in enumerate(axes):
    ax.axvline(
        30, color="#888888",
        linestyle=":", lw=1
    )
    ax.set_xlabel("Training epoch")
    ax.set_xlim(1, 100)
    ax.legend()
    grid(ax)
    panel(ax, f"({chr(97+i)})")

axes[0].set_ylabel("Training loss")
axes[1].set_ylabel("Validation macro Dice")

save(fig, "fig08_learning_curves")


# Figure 09: Domain-specific validation learning curves

fig, axes = plt.subplots(
    1, 3, figsize=(12, 4)
)

for i, (ax, domain) in enumerate(zip(axes, DOMAINS)):
    for m in ("B", "C", "D"):
        ax.plot(
            [r["epoch"] for r in history[m]],
            [
                r["validation_domains"][domain]["dice"]
                for r in history[m]
            ],
            color=COLORS[m],
            label=LABELS[m],
            lw=1.3,
        )

        best_epoch = summaries[m]["best_epoch"]
        best_record = history[m][best_epoch - 1]

        ax.scatter(
            best_epoch,
            best_record["validation_domains"][domain]["dice"],
            marker="*",
            s=80,
            color=COLORS[m],
            edgecolor="black",
            zorder=5,
        )

    ax.axvline(30, color="#888888", linestyle=":")
    ax.set_title(DOMAIN_LABELS[i])
    ax.set_xlabel("Training epoch")
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 1)
    grid(ax)
    panel(ax, f"({chr(97+i)})")

axes[0].set_ylabel("Validation Dice")
axes[0].legend()

save(fig, "fig09_domain_learning_curves")


# Figure 10: EMPS paired bootstrap intervals

fig, axes = plt.subplots(
    1, 2, figsize=(10, 3.8)
)

names = [f"{a}_vs_{b}" for a,b in comparisons]
labels = [f"{a} - {b}" for a,b in comparisons]

for i, (ax, metric) in enumerate(
    zip(axes, ["dice", "iou"])
):
    for j, name in enumerate(names):
        ci = uncertainty["comparisons"][name][metric][
            "domains"
        ]["EMPS"]["bootstrap"]

        v = ci["estimate"]
        lo = ci["ci95_lower"]
        hi = ci["ci95_upper"]

        ax.errorbar(
            v, j,
            xerr=[[v-lo], [hi-v]],
            fmt="o",
            capsize=4,
            color=[COLORS["B"], COLORS["C"], "#555555", COLORS["D"], "#CC6677", "#882255"][j],
        )

    ax.axvline(0, color="black", linestyle="--", lw=1)
    ax.set_yticks(range(len(names)), labels)
    ax.invert_yaxis()
    ax.set_xlabel(
        "Difference in " + (
            "Dice" if metric == "dice" else "IoU"
        )
    )

    ax.grid(axis="x", alpha=0.2)
    panel(ax, f"({chr(97+i)})")

fig.suptitle(
    "EMPS paired bootstrap: 95% intervals, 20,000 resamples"
)

save(fig, "fig10_bootstrap_intervals")


# Figure 11: Group sensitivity

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for j, name in enumerate(names):
    result = uncertainty["comparisons"][name]["dice"]

    groups = result["domains"]["HRTEM"]["group_details"]

    assert len(groups) == 2

    axes[0].bar(
        np.arange(2) + (j - 2.5) * 0.13,
        [g["mean_difference"] for g in groups],
        width=0.13,
        label=labels[j],
        color=[COLORS["B"], COLORS["C"], "#66CCAA", COLORS["D"], "#CC6677", "#882255"][j],
    )

axes[0].set_xticks(
    [0, 1],
    ["20 nm Au\n(n=39)", "5 nm Au noise series\n(n=23)"],
)

axes[0].set_ylabel("Mean paired Dice difference")
axes[0].set_title("HRTEM source groups")
axes[0].legend()

for j, key in enumerate([
    "macro_record_weighted_difference",
    "macro_group_balanced_difference",
]):
    axes[1].bar(
        np.arange(len(names)) + (j - 0.5) * 0.32,
        [
            uncertainty["comparisons"][n]["dice"][key]
            for n in names
        ],
        width=0.32,
        color=["#4477AA", "#228833"][j],
        label=[
            "Record-weighted within domains",
            "Group-balanced within domains",
        ][j],
    )

axes[1].set_xticks(range(len(names)), labels)
axes[1].set_ylabel("Macro Dice difference")
axes[1].set_title("Aggregation sensitivity")
axes[1].legend(fontsize=8)

for i, ax in enumerate(axes):
    ax.axhline(0, color="black", lw=0.8)
    grid(ax)
    panel(ax, f"({chr(97+i)})")

save(fig, "fig11_group_sensitivity")


# Figure 12: Runtime

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

for j, m in enumerate(MODELS):
    scores = [
        stats[m]["domains"][d]["inference_seconds"]["median"]
        for d in DOMAINS
    ]

    assert all(v > 0 for v in scores)

    axes[0].bar(
        x + (j - 1.5) * w,
        scores,
        width=w,
        color=COLORS[m],
        label=LABELS[m],
    )

axes[0].set_yscale("log")
axes[0].set_xticks(x, DOMAIN_LABELS)
axes[0].set_ylabel("Median inference time (s/record)")
axes[0].legend()

for j, m in enumerate(("B", "C", "D")):
    train_hours = sum(
        r["training_seconds"] for r in history[m]
    ) / 3600

    epoch_hours = sum(
        r["epoch_seconds"] for r in history[m]
    ) / 3600

    axes[1].bar(
        j, train_hours,
        color=COLORS[m],
    )

    axes[1].bar(
        j, epoch_hours-train_hours,
        bottom=train_hours,
        color="#BBBBBB",
        label="Other epoch time" if j == 0 else None,
    )

    axes[1].text(
        j, epoch_hours + 0.08,
        f"{epoch_hours:.2f} h",
        ha="center", fontsize=9,
    )

axes[1].set_xticks(
    [0, 1, 2], [LABELS["B"], LABELS["C"], LABELS["D"]]
)

axes[1].set_ylabel("Summed epoch duration (hours)")
axes[1].legend()

for i, ax in enumerate(axes):
    grid(ax)
    panel(ax, f"({chr(97+i)})")

save(fig, "fig12_runtime")


# Figure 13: Best within 30 and 100 epochs

fig, ax = plt.subplots(figsize=(7, 4.5))

for j, m in enumerate(("B", "C")):
    short_run = runs[m] + "_30epochs"

    short = load(
        EXP / "runs" / short_run / "summary.json"
    )

    short_history = load(
        EXP / "runs" / short_run / "history.json"
    )

    assert short_history == history[m][:30]

    scores = [
        short["baseline_macro_dice"],
        short["best_macro_dice"],
        summaries[m]["best_macro_dice"],
    ]

    bars = ax.bar(
        np.arange(3) + (j - 0.5) * 0.32,
        scores,
        width=0.32,
        color=COLORS[m],
        label=LABELS[m],
    )

    ax.bar_label(
        bars, fmt="%.3f",
        fontsize=9, padding=3
    )

ax.set_xticks(
    range(3),
    ["Initial model", "Best within\n30 epochs",
     "Best within\n100 epochs"],
)

ax.set_ylim(0, 0.65)
ax.set_ylabel("Validation macro Dice")
ax.legend()
grid(ax)

save(fig, "fig13_epoch_extension")


# Verify all generated files

assert len(generated) == 13

for name in generated:
    for ext in ("png", "svg"):
        path = OUT / f"{name}.{ext}"
        assert path.is_file()
        assert path.stat().st_size > 0

print("\n===== FIGURE GENERATION SUMMARY =====")
print("Quantitative figures:", len(generated))
print("PNG files:", len(list(OUT.glob("fig*.png"))))
print("SVG files:", len(list(OUT.glob("fig*.svg"))))
print("Output directory:", OUT)

print("\n===== QUANTITATIVE FIGURE GENERATION PASSED =====")
