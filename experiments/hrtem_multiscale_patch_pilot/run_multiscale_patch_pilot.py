import ast
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from ncempy.io import dm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)

root = Path("experiments/gpu_100_epochs_checkpoint")
output = Path("/output")

# Load the original model architecture.
tree = ast.parse((root / "train_report.py").read_text())

classes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
]

namespace = {"torch": torch, "nn": nn}

exec(
    compile(
        ast.Module(body=classes, type_ignores=[]),
        "train_report.py",
        "exec"
    ),
    namespace
)

model = namespace["TinyUNet"]()

checkpoint = torch.load(
    root / "artifacts/best_model.pt",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()
model.requires_grad_(False)

threshold = float(checkpoint["prediction_threshold"])

# Reuse exactly the same nine pilot images.
previous = json.loads(
    Path(
        "experiments/hrtem_zero_shot_pilot/pilot_results.json"
    ).read_text()
)

image_root = Path("Data/Raw/HRTEM/images")
label_root = Path("Data/Raw/HRTEM/labels")

results = []
counts = {}

print("HRTEM MULTI-SCALE PATCH ZERO-SHOT PILOT")
print("=" * 60)
print("Best epoch:", checkpoint["best_epoch"])
print("Frozen threshold:", threshold)
print("Patch sizes: 256 x 256 and 512 x 512")
print("Strides: 128 and 256")
print("Model input: 256 x 256")
print("Fusion weights: 0.5 and 0.5")
print("Overlap: 50%")
print("Stitching: weighted Hann averaging")
print("Batch size: 8", flush=True)


def metrics(prediction, mask):

    tp = int(np.logical_and(prediction, mask).sum())
    fp = int(np.logical_and(prediction, ~mask).sum())
    fn = int(np.logical_and(~prediction, mask).sum())

    d = 2 * tp + fp + fn
    u = tp + fp + fn

    return {
        "dice": 2 * tp / d if d else 1.0,
        "iou": tp / u if u else 1.0,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None
    }


for old in previous["individual_results"]:

    material = old["material"]
    relative = Path(old["image"])

    image_path = image_root / relative

    label_path = (
        label_root / relative.parent
        / (image_path.stem + "_label.png")
    )

    counts[material] = counts.get(material, 0) + 1

    print("\nProcessing:", material, image_path.name,
          flush=True)

    image = np.asarray(
        dm.dmReader(str(image_path))["data"],
        dtype=np.float32
    )

    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Invalid image")

    lo = float(image.min())
    hi = float(image.max())

    if hi <= lo:
        raise ValueError("Constant-intensity image")

    # Same normalization as the full-image pilot.
    image8 = np.rint(
        np.clip((image - lo) / (hi - lo), 0, 1) * 255
    ).astype(np.uint8)

    del image
    gc.collect()

    with Image.open(label_path) as lab:
        label = np.asarray(lab)

    if label.shape != image8.shape:
        raise ValueError("Image and mask shape mismatch")

    if not np.isin(label, [0, 255]).all():
        raise ValueError("Expected binary mask")

    mask = label > 0
    del label

    h, w = image8.shape

    if h % 256 or w % 256:
        raise ValueError("Unexpected image dimensions")

    def reconstruct_probability(patch_size):

        stride = patch_size // 2

        if h % patch_size or w % patch_size:
            raise ValueError("Unexpected image dimensions")

        probability = np.zeros((h, w), dtype=np.float32)
        weight_sum = np.zeros((h, w), dtype=np.float32)

        hann = np.hanning(patch_size).astype(np.float32)

        weights = np.maximum(
            np.outer(hann, hann), 0.001
        ).astype(np.float32)

        positions = [
            (y, x)
            for y in range(0, h - patch_size + 1, stride)
            for x in range(0, w - patch_size + 1, stride)
        ]

        print(
            f"Scale: {patch_size} x {patch_size}",
            flush=True
        )

        with torch.inference_mode():

            for start in range(0, len(positions), 8):

                batch_positions = positions[start:start+8]

                batch = np.stack([
                    np.asarray(
                        Image.fromarray(
                            image8[
                                y:y+patch_size,
                                x:x+patch_size
                            ]
                        ).resize(
                            (256, 256),
                            Image.Resampling.BILINEAR
                        )
                    )
                    if patch_size != 256
                    else image8[y:y+256, x:x+256]
                    for y, x in batch_positions
                ])

                tensor = torch.from_numpy(
                    batch.astype(np.float32) / 255.0
                )[:, None]

                probs = torch.sigmoid(
                    model(tensor)
                )[:, 0].numpy()

                for (y, x), p in zip(batch_positions, probs):

                    if patch_size != 256:
                        p = np.asarray(
                            Image.fromarray(p).resize(
                                (patch_size, patch_size),
                                Image.Resampling.BILINEAR
                            )
                        )

                    probability[
                        y:y+patch_size,
                        x:x+patch_size
                    ] += p * weights

                    weight_sum[
                        y:y+patch_size,
                        x:x+patch_size
                    ] += weights

                if (
                    (start + 8) % 128 == 0
                    or start + 8 >= len(positions)
                ):
                    print(
                        f"Processed "
                        f"{min(start+8, len(positions))}"
                        f"/{len(positions)} patches",
                        flush=True
                    )

        if weight_sum.min() <= 0:
            raise RuntimeError("Uncovered image pixels")

        np.divide(
            probability, weight_sum, out=probability
        )

        if not np.isfinite(probability).all():
            raise RuntimeError("Invalid probability map")

        return probability, len(positions)

    probability, count_256 = reconstruct_probability(256)

    gc.collect()

    probability_512, count_512 = reconstruct_probability(512)

    # Equal-weight probability fusion at native resolution.
    np.add(probability, probability_512, out=probability)
    probability *= 0.5

    del probability_512
    gc.collect()

    print("Multi-scale probability fusion complete", flush=True)

    prediction = probability >= threshold

    # Native-resolution segmentation metrics.
    native = metrics(prediction, mask)

    # Common 256 x 256 evaluation grid for comparison
    # with the previous full-image experiment.
    small_mask = np.asarray(
        Image.fromarray(
            mask.astype(np.uint8) * 255
        ).resize(
            (256, 256),
            Image.Resampling.NEAREST
        )
    ) > 0

    small_prediction = np.asarray(
        Image.fromarray(
            prediction.astype(np.uint8) * 255
        ).resize(
            (256, 256),
            Image.Resampling.NEAREST
        )
    ) > 0

    common = metrics(small_prediction, small_mask)

    result = {
        "material": material,
        "image": str(relative),
        "patches": count_256 + count_512,
        "patches_256": count_256,
        "patches_512": count_512,
        "native_metrics": native,
        "common_grid_metrics": common,
        "full_image_dice": old["dice"],
        "full_image_iou": old["iou"],
        "true_foreground_fraction": float(mask.mean()),
        "predicted_foreground_fraction": float(
            prediction.mean()
        )
    }

    results.append(result)

    print(f"Native Dice: {native['dice']:.4f}")
    print(f"Native IoU: {native['iou']:.4f}")
    print(f"Common-grid Dice: {common['dice']:.4f}")
    print(f"Common-grid IoU: {common['iou']:.4f}")
    print(f"Previous Dice: {old['dice']:.4f}")
    print(f"True foreground: {mask.mean():.4f}")
    print(f"Predicted foreground: {prediction.mean():.4f}",
          flush=True)

    # Memory-efficient visualization.
    small_image = np.asarray(
        Image.fromarray(image8).resize(
            (512, 512),
            Image.Resampling.BILINEAR
        )
    )

    small_probability = np.asarray(
        Image.fromarray(probability).resize(
            (512, 512),
            Image.Resampling.BILINEAR
        )
    )

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))

    axes[0].imshow(small_image, cmap="gray")
    axes[0].set_title("HRTEM input")

    axes[1].imshow(small_mask, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground truth")

    axes[2].imshow(
        small_probability,
        cmap="viridis",
        vmin=0, vmax=1
    )
    axes[2].set_title("Multi-scale probability")

    axes[3].imshow(
        small_prediction,
        cmap="gray",
        vmin=0, vmax=1
    )
    axes[3].set_title("Multi-scale prediction")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{material} | Native Dice = {native['dice']:.4f}"
        f" | IoU = {native['iou']:.4f}"
    )

    fig.tight_layout()

    fig.savefig(
        output / f"{material}_{counts[material]}_patch.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close(fig)

    del image8, mask, probability, prediction
    del small_image, small_probability
    del small_mask, small_prediction

    gc.collect()

    # Save intermediate results after every image.
    (output / "patch_results.json").write_text(
        json.dumps({"individual_results": results}, indent=2)
    )


print("\nPATCH PILOT COMPARISON")
print("=" * 60)

summary = {}

for material in ["Au", "Ag", "CdSe"]:

    subset = [
        r for r in results
        if r["material"] == material
    ]

    summary[material] = {
        "images": len(subset),
        "full_image_dice": float(np.mean([
            r["full_image_dice"] for r in subset
        ])),
        "patch_native_dice": float(np.mean([
            r["native_metrics"]["dice"] for r in subset
        ])),
        "patch_native_iou": float(np.mean([
            r["native_metrics"]["iou"] for r in subset
        ])),
        "patch_common_grid_dice": float(np.mean([
            r["common_grid_metrics"]["dice"] for r in subset
        ])),
        "patch_common_grid_iou": float(np.mean([
            r["common_grid_metrics"]["iou"] for r in subset
        ]))
    }

    print(material)

    for key, value in summary[material].items():
        print(key, ":", value)

report = {
    "experiment": "HRTEM multi-scale overlapping patch zero-shot pilot",
    "patch_sizes": [256, 512],
    "strides": [128, 256],
    "model_input_size": 256,
    "fusion_weights": [0.5, 0.5],
    "fusion_method": "arithmetic probability averaging",
    "overlap_fraction": 0.5,
    "stitching": "weighted Hann averaging",
    "minimum_weight": 0.001,
    "threshold": threshold,
    "best_epoch": int(checkpoint["best_epoch"]),
    "summary": summary,
    "individual_results": results
}

(output / "patch_results.json").write_text(
    json.dumps(report, indent=2)
)

print("\nHRTEM MULTI-SCALE PATCH PILOT COMPLETE")
