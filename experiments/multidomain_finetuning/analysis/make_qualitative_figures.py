import json
import gc
from pathlib import Path

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

EXP = Path(__file__).resolve().parents[1]
ANALYSIS = EXP / "analysis"
OUT = ANALYSIS / "figures"
EXAMPLES = EXP / "evaluation/full/examples"

OUT.mkdir(parents=True, exist_ok=True)

DOMAINS = ["EMPS", "HRTEM", "Co3O4"]

DOMAIN_LABELS = {
    "EMPS": "EMPS",
    "HRTEM": "HRTEM",
    "Co3O4": r"Co$_3$O$_4$",
}

MODELS = ["A", "B", "C", "D"]
DINO = EXP.parent / "dinov2_segmentation" / "evaluation/full"

MAX_DISPLAY_SIZE = 1024

DISPLAY_METHODS = {"A", "B", "C", "D", "otsu"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "svg.fonttype": "none",
})

rows = json.loads(
    (EXP / "evaluation/full/image_results.json").read_text()
)

rows += json.loads((DINO / "image_results.json").read_text())

index = {
    (r["method"], r["image_id"]): r
    for r in rows
}

assert len(rows) == 1575
assert len(index) == 1575

generated = []
examples = {d: [] for d in DOMAINS}

def load_gray(path):
    with Image.open(path) as im:
        return np.array(im.convert("L"))

def load_mask(path):
    mask = load_gray(path)

    assert set(np.unique(mask)).issubset(
        {0, 1, 255}
    ), path

    return mask > 0

def display_array(array):
    """Reduce display resolution only.

    Scientific metrics are verified before this step.
    Use identical sampling for images and binary masks.
    """

    step = max(
        1,
        (max(array.shape[:2]) + MAX_DISPLAY_SIZE - 1)
        // MAX_DISPLAY_SIZE
    )

    return array[::step, ::step].copy()


def save(fig, name):

    for ext in ("png", "svg"):
        path = OUT / f"{name}.{ext}"

        fig.savefig(
            path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )

        assert path.stat().st_size > 0

    plt.close(fig)
    gc.collect()
    generated.append(name)

    print("Generated:", name)

def show(ax, array, title=None):

    if array.ndim == 2:
        ax.imshow(
            array,
            cmap="gray",
            vmin=0,
            vmax=1 if array.dtype == bool else 255,
            interpolation="nearest",
        )
    else:
        ax.imshow(
            array,
            interpolation="nearest",
        )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(False)

    if title:
        ax.set_title(title, fontsize=10)

def error_map(gt, pred):

    rgb = np.zeros(
        (*gt.shape, 3),
        dtype=np.uint8,
    )

    rgb[:] = (25, 25, 25)

    rgb[gt & pred] = (40, 167, 69)
    rgb[~gt & pred] = (229, 57, 53)
    rgb[gt & ~pred] = (57, 121, 232)

    return rgb

def verify_mask(gt, pred, row):

    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    tn = int(np.count_nonzero(~gt & ~pred))

    assert (tp, fp, fn, tn) == (
        row["tp"],
        row["fp"],
        row["fn"],
        row["tn"],
    ), (row["method"], row["image_id"])

    denominator = 2 * tp + fp + fn

    dice = (
        2 * tp / denominator
        if denominator else 1.0
    )

    assert abs(dice - row["dice"]) < 1e-12

    union = tp + fp + fn
    iou = tp / union if union else 1.0

    assert abs(iou - row["iou"]) < 1e-12

print("===== VERIFYING SAVED PREDICTION EXAMPLES =====")

for folder in sorted(EXAMPLES.iterdir()):

    if not folder.is_dir():
        continue

    record = json.loads(
        (folder / "record.json").read_text()
    )

    image_id = record["image_id"]

    domain = index[("A", image_id)]["dataset"]

    assert domain in DOMAINS

    image = load_gray(folder / "image.png")
    gt = load_mask(folder / "ground_truth.png")

    assert image.shape == gt.shape

    predictions = {}

    for method in (
        "A", "B", "C", "D",
        "background", "otsu", "identity"
    ):

        pred_folder = DINO / "examples" / folder.name if method == "D" else folder
        pred = load_mask(pred_folder / f"{method}.png")

        assert pred.shape == gt.shape

        row = index[(method, image_id)]

        assert image.shape == (
            row["height"],
            row["width"],
        )

        verify_mask(gt, pred, row)

        if method in DISPLAY_METHODS:
            predictions[method] = display_array(pred)

        del pred

    examples[domain].append({
        "folder": folder.name,
        "image_id": image_id,
        "image": display_array(image),
        "gt": display_array(gt),
        "predictions": predictions,
    })

    print(
        folder.name,
        image.shape,
        "all seven masks verified",
        "display shape:",
        examples[domain][-1]["image"].shape
    )

    del image, gt, predictions
    gc.collect()

assert all(
    len(examples[d]) == 3 for d in DOMAINS
)

print("All nine examples verified against saved metrics.")

# Figures 14-16: Dataset-specific comparisons

for i, domain in enumerate(DOMAINS):

    fig, axes = plt.subplots(
        3, 7,
        figsize=(15, 7.5),
        layout="constrained",
    )

    for r, example in enumerate(examples[domain]):

        image_id = example["image_id"]

        show(
            axes[r, 0],
            example["image"],
            "Input TEM" if r == 0 else None,
        )

        axes[r, 0].set_ylabel(
            example["folder"],
            fontsize=9,
        )

        show(
            axes[r, 1],
            example["gt"],
            "Ground truth" if r == 0 else None,
        )

        for c, method in enumerate(
            ["A", "B", "C", "D", "otsu"], start=2
        ):

            label = (
                "Otsu" if method == "otsu"
                else "Model " + method
            )

            show(
                axes[r, c],
                example["predictions"][method],
                label if r == 0 else None,
            )

            score = index[(method, image_id)]["dice"]

            axes[r, c].set_xlabel(
                f"Dice = {score:.3f}",
                fontsize=9,
            )

    fig.suptitle(
        DOMAIN_LABELS[domain]
        + " held-out segmentation examples",
        fontsize=13,
    )

    save(
        fig,
        f"fig{14+i:02d}_{domain.lower()}_segmentation"
    )

# Figures 17-19: Pixel-level error maps

legend = [
    Patch(
        facecolor="#28a745",
        label="True positive"
    ),
    Patch(
        facecolor="#e53935",
        label="False positive"
    ),
    Patch(
        facecolor="#3979e8",
        label="False negative"
    ),
    Patch(
        facecolor="#191919",
        label="True negative"
    ),
]

for i, domain in enumerate(DOMAINS):

    fig, axes = plt.subplots(
        3, 6,
        figsize=(12, 8),
    )

    for r, example in enumerate(examples[domain]):

        image_id = example["image_id"]

        show(
            axes[r, 0],
            example["image"],
            "Input TEM" if r == 0 else None,
        )

        axes[r, 0].set_ylabel(
            example["folder"],
            fontsize=9,
        )

        show(
            axes[r, 1],
            example["gt"],
            "Ground truth" if r == 0 else None,
        )

        for c, method in enumerate(MODELS, start=2):

            errors = error_map(
                example["gt"],
                example["predictions"][method],
            )

            show(
                axes[r, c],
                errors,
                "Model " + method if r == 0 else None,
            )

            row = index[(method, image_id)]

            axes[r, c].set_xlabel(
                f"Dice = {row['dice']:.3f}",
                fontsize=9,
            )

    fig.suptitle(
        DOMAIN_LABELS[domain]
        + " pixel-level segmentation errors",
        fontsize=13,
    )

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        frameon=False,
    )

    fig.tight_layout(
        rect=(0, 0.06, 1, 0.95)
    )

    save(
        fig,
        f"fig{17+i:02d}_{domain.lower()}_error_maps"
    )

# Figure 20: Cross-domain overview
# Use the middle preselected example from each domain.
# Do not select examples according to model performance.

fig, axes = plt.subplots(
    3, 6,
    figsize=(11, 7.5),
    layout="constrained",
)

for r, domain in enumerate(DOMAINS):

    example = examples[domain][1]

    image_id = example["image_id"]

    show(
        axes[r, 0],
        example["image"],
        "Input TEM" if r == 0 else None,
    )

    axes[r, 0].set_ylabel(
        DOMAIN_LABELS[domain]
        + "\n" + example["folder"],
        fontsize=10,
    )

    show(
        axes[r, 1],
        example["gt"],
        "Ground truth" if r == 0 else None,
    )

    for c, method in enumerate(MODELS, start=2):

        show(
            axes[r, c],
            example["predictions"][method],
            "Model " + method if r == 0 else None,
        )

        score = index[(method, image_id)]["dice"]

        axes[r, c].set_xlabel(
            f"Dice = {score:.3f}",
            fontsize=9,
        )

fig.suptitle(
    "Cross-domain segmentation comparison",
    fontsize=13,
)

save(fig, "fig20_cross_domain_overview")

assert len(generated) == 7

for name in generated:

    for ext in ("png", "svg"):

        path = OUT / f"{name}.{ext}"

        assert path.is_file()
        assert path.stat().st_size > 0

print("\n===== QUALITATIVE FIGURE SUMMARY =====")

print("Verified microscopy examples:", 9)
print("Verified prediction masks:", 63)
print("Maximum display dimension:", MAX_DISPLAY_SIZE)
print("Metrics verified at original image resolution")
print("Qualitative figures:", len(generated))
print("Total PNG files:", len(list(OUT.glob("fig*.png"))))
print("Total SVG files:", len(list(OUT.glob("fig*.svg"))))

print("\n===== QUALITATIVE FIGURE GENERATION PASSED =====")
