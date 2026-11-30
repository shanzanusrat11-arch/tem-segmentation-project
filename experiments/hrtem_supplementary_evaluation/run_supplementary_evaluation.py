import argparse
import ast
import gc
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from ncempy.io import dm

# --------------------------------------------------
# 1. Command-line arguments
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--device",
    choices=["cpu", "cuda"],
    default="cpu"
)

parser.add_argument(
    "--limit",
    type=int,
    default=None
)

parser.add_argument(
    "--pilot",
    action="store_true"
)

args = parser.parse_args()
if args.pilot:
    raise ValueError("Supplementary evaluation has no pilot images")

if args.limit is not None and args.limit < 1:
    raise ValueError("Limit must be positive")

torch.set_num_threads(2)

if args.device == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available")

device = torch.device(args.device)

# --------------------------------------------------
# 2. Load frozen configuration and manifest
# --------------------------------------------------

evaluation = Path("experiments/hrtem_supplementary_evaluation")
root = Path("experiments/gpu_100_epochs_checkpoint")

config_path = evaluation / "config.json"
manifest_path = evaluation / "manifest.json"

config = json.loads(config_path.read_text())
manifest = json.loads(manifest_path.read_text())

assert config["configuration_frozen"] is True
assert config["fine_tuning"] is False
assert config["extraction_size"] == 256
assert config["model_input_size"] == 256
assert config["stride"] == 128
assert config["threshold"] == 0.5
assert config["batch_size"] == 8
assert config["minimum_weight"] == 0.001
assert config["overlap_fraction"] == 0.5
assert config["stitching"] == "weighted Hann averaging"

patch_size = config["extraction_size"]
stride = config["stride"]
batch_size = config["batch_size"]
threshold = config["threshold"]
minimum_weight = config["minimum_weight"]

records = manifest["records"]

assert len(records) == 54
assert len({r["image"] for r in records}) == 54

counts = Counter(r["subset"] for r in records)

assert counts["pilot"] == 0
assert counts["same_group_evaluation"] == 0
assert counts["unseen_group_evaluation"] == 54

pilot_groups = set(manifest["pilot_groups"])

for record in records:
    if record["subset"] == "unseen_group_evaluation":
        assert record["acquisition_group"] not in pilot_groups

if args.pilot:
    selected = [
        r for r in records
        if r["subset"] == "pilot"
    ]
else:
    selected = [
        r for r in records
        if r["subset"] != "pilot"
    ]

# --------------------------------------------------
# 3. Verify and load trained model
# --------------------------------------------------

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


checkpoint_path = root / "artifacts/best_model.pt"

expected_hash = (
    evaluation / "checkpoint.sha256"
).read_text().split()[0]

actual_hash = fingerprint(checkpoint_path)

assert actual_hash == expected_hash, (
    "Checkpoint fingerprint mismatch"
)

tree = ast.parse(
    (root / "train_report.py").read_text()
)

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
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

assert int(checkpoint["best_epoch"]) == config["best_epoch"]
assert float(checkpoint["prediction_threshold"]) == threshold

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()
model.requires_grad_(False)

print("Checkpoint fingerprint: VERIFIED")
print("Best epoch:", checkpoint["best_epoch"])
print("Threshold:", threshold)
print("Device:", device)

# --------------------------------------------------
# 4. Prepare incremental results and resume
# --------------------------------------------------

output = Path("/output")
output.mkdir(parents=True, exist_ok=True)

filename = (
    f"pilot_reproduction_{args.device}.json"
    if args.pilot
    else f"final_results_{args.device}.json"
)

result_path = output / filename

identity = {
    "checkpoint_sha256": actual_hash,
    "config_sha256": fingerprint(config_path),
    "manifest_sha256": fingerprint(manifest_path),
    "architecture_sha256": fingerprint(
        root / "train_report.py"
    ),
    "script_sha256": fingerprint(Path(__file__)),
    "device": args.device,
    "torch_version": str(torch.__version__),
    "pilot_mode": args.pilot
}

if result_path.exists():

    report = json.loads(result_path.read_text())

    if report["identity"] != identity:
        raise RuntimeError(
            "Existing results have different experiment settings"
        )

    results = report["individual_results"]

else:

    results = []

completed = {r["image"] for r in results}

assert len(completed) == len(results)
assert completed.issubset(
    {r["image"] for r in selected}
)

pending = [
    r for r in selected
    if r["image"] not in completed
]

if args.limit is not None:
    pending = pending[:args.limit]

print("\nHRTEM FINAL EVALUATION")
print("=" * 65)
print("Pilot mode:", args.pilot)
print("Total selected:", len(selected))
print("Previously completed:", len(completed))
print("Images to process now:", len(pending))
print("Results file:", result_path, flush=True)

# --------------------------------------------------
# 5. Metrics
# --------------------------------------------------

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
        "recall": tp / (tp + fn) if tp + fn else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "true_foreground_fraction": float(mask.mean()),
        "predicted_foreground_fraction": float(
            prediction.mean()
        )
    }


def synchronize():
    if device.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------
# 6. Image and mask loading
# --------------------------------------------------

image_root = Path("Data/Raw/HRTEM/images")
label_root = Path("Data/Raw/HRTEM/labels")


def load_image(record):

    image = np.asarray(
        dm.dmReader(
            str(image_root / record["image"])
        )["data"],
        dtype=np.float32
    )

    if image.ndim != 2:
        raise ValueError("Expected 2D image")

    if not np.isfinite(image).all():
        raise ValueError("Invalid image values")

    lo = float(image.min())
    hi = float(image.max())

    if hi <= lo:
        raise ValueError("Constant-intensity image")

    image8 = np.rint(
        np.clip(
            (image - lo) / (hi - lo), 0, 1
        ) * 255
    ).astype(np.uint8)

    del image

    with Image.open(label_root / record["mask"]) as lab:
        label = np.asarray(lab)

    if label.shape != image8.shape:
        raise ValueError("Image and mask shape mismatch")

    if not np.isin(label, [0, 255]).all():
        raise ValueError("Expected binary mask")

    return image8, label > 0


def resize_mask(mask):

    return np.asarray(
        Image.fromarray(
            mask.astype(np.uint8) * 255
        ).resize(
            (256, 256),
            Image.Resampling.NEAREST
        )
    ) > 0


# --------------------------------------------------
# 7. Full-image baseline
# --------------------------------------------------

def full_image_inference(image8):

    small_image = np.asarray(
        Image.fromarray(image8).resize(
            (256, 256),
            Image.Resampling.BILINEAR
        )
    )

    tensor = torch.from_numpy(
        small_image.astype(np.float32) / 255.0
    )[None, None].to(device)

    with torch.inference_mode():

        probability = torch.sigmoid(
            model(tensor)
        )[0, 0].cpu().numpy()

    return probability >= threshold


# --------------------------------------------------
# 8. Overlapping patch inference
# --------------------------------------------------

def axis_positions(length):

    positions = list(
        range(0, length - patch_size + 1, stride)
    )

    last = length - patch_size

    if positions[-1] != last:
        positions.append(last)

    return positions


def patch_inference(image8):

    original_h, original_w = image8.shape

    pad_h = max(0, patch_size - original_h)
    pad_w = max(0, patch_size - original_w)

    if pad_h or pad_w:

        image8 = np.pad(
            image8,
            ((0, pad_h), (0, pad_w)),
            mode="edge"
        )

    h, w = image8.shape

    probability = np.zeros(
        (h, w), dtype=np.float32
    )

    weight_sum = np.zeros(
        (h, w), dtype=np.float32
    )

    hann = np.hanning(patch_size).astype(np.float32)

    weights = np.maximum(
        np.outer(hann, hann),
        minimum_weight
    ).astype(np.float32)

    positions = [
        (y, x)
        for y in axis_positions(h)
        for x in axis_positions(w)
    ]

    with torch.inference_mode():

        for start in range(
            0, len(positions), batch_size
        ):

            batch_positions = positions[
                start:start + batch_size
            ]

            batch = np.stack([
                image8[
                    y:y + patch_size,
                    x:x + patch_size
                ]
                for y, x in batch_positions
            ])

            tensor = torch.from_numpy(
                batch.astype(np.float32) / 255.0
            )[:, None].to(device)

            probs = torch.sigmoid(
                model(tensor)
            )[:, 0].cpu().numpy()

            for (y, x), p in zip(
                batch_positions, probs
            ):

                probability[
                    y:y + patch_size,
                    x:x + patch_size
                ] += p * weights

                weight_sum[
                    y:y + patch_size,
                    x:x + patch_size
                ] += weights

            done = min(
                start + batch_size,
                len(positions)
            )

            if done % 128 == 0 or done == len(positions):

                print(
                    f"Processed {done}/{len(positions)} patches",
                    flush=True
                )

    if weight_sum.min() <= 0:
        raise RuntimeError("Uncovered image pixels")

    np.divide(
        probability,
        weight_sum,
        out=probability
    )

    del weight_sum

    prediction = (
        probability[:original_h, :original_w]
        >= threshold
    )

    return prediction, len(positions)


# --------------------------------------------------
# 9. Statistical summaries
# --------------------------------------------------

def summarize(rows):

    summary = {"images": len(rows)}

    for method in [
        "full_image_metrics",
        "patch_native_metrics",
        "patch_common_grid_metrics"
    ]:

        summary[method] = {}

        for key in [
            "dice",
            "iou",
            "precision",
            "recall",
            "true_foreground_fraction",
            "predicted_foreground_fraction"
        ]:

            values = [
                r[method][key]
                for r in rows
                if r[method][key] is not None
            ]

            summary[method][key] = {
                "mean": float(np.mean(values))
                if values else None,
                "std": float(np.std(values))
                if values else None,
                "valid_images": len(values)
            }

    summary["mean_full_image_seconds"] = (
        float(np.mean([
            r["full_image_seconds"] for r in rows
        ])) if rows else None
    )

    summary["mean_patch_seconds"] = (
        float(np.mean([
            r["patch_seconds"] for r in rows
        ])) if rows else None
    )

    return summary


def grouped_summary(key):

    groups = sorted({
        r[key] for r in results
    })

    return {
        group: summarize([
            r for r in results
            if r[key] == group
        ])
        for group in groups
    }


def save_results():

    report = {
        "identity": identity,
        "configuration": config,
        "expected_images": len(selected),
        "completed_images": len(results),
        "complete": len(results) == len(selected),
        "summary": {
            "overall": summarize(results),
            "by_material": grouped_summary("material"),
            "by_subset": grouped_summary("subset"),
            "by_acquisition_group": grouped_summary(
                "acquisition_group"
            )
        },
        "individual_results": results
    }

    temporary = result_path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ) + "\n"
    )

    temporary.replace(result_path)


# --------------------------------------------------
# 10. Evaluate one image at a time
# --------------------------------------------------

for record in pending:

    print("\n" + "=" * 65)

    print(
        f"Image {len(results) + 1}/{len(selected)}"
    )

    print("Material:", record["material"])
    print("Subset:", record["subset"])
    print("Image:", record["image"], flush=True)

    total_start = time.perf_counter()

    image8, mask = load_image(record)

    h, w = image8.shape

    print("Native dimensions:", h, "x", w)

    small_mask = resize_mask(mask)

    synchronize()
    start = time.perf_counter()

    full_prediction = full_image_inference(image8)

    synchronize()
    full_seconds = time.perf_counter() - start

    full_metrics = metrics(
        full_prediction, small_mask
    )

    synchronize()
    start = time.perf_counter()

    patch_prediction, number_patches = (
        patch_inference(image8)
    )

    synchronize()
    patch_seconds = time.perf_counter() - start

    native_metrics = metrics(
        patch_prediction, mask
    )

    common_metrics = metrics(
        resize_mask(patch_prediction),
        small_mask
    )

    result = {
        **record,
        "height": h,
        "width": w,
        "patches": number_patches,
        "full_image_metrics": full_metrics,
        "patch_native_metrics": native_metrics,
        "patch_common_grid_metrics": common_metrics,
        "full_image_seconds": full_seconds,
        "patch_seconds": patch_seconds,
        "total_seconds": (
            time.perf_counter() - total_start
        )
    }

    results.append(result)

    save_results()

    print(
        f"Full-image Dice: {full_metrics['dice']:.6f}"
    )

    print(
        f"Patch native Dice: {native_metrics['dice']:.6f}"
    )

    print(
        f"Patch common Dice: {common_metrics['dice']:.6f}"
    )

    print(
        f"Patch common IoU: {common_metrics['iou']:.6f}"
    )

    print(f"Patch inference time: {patch_seconds:.2f} s")

    print(
        f"Saved {len(results)}/{len(selected)} images",
        flush=True
    )

    del image8, mask, small_mask
    del full_prediction, patch_prediction

    gc.collect()

# --------------------------------------------------
# 11. Final status
# --------------------------------------------------

save_results()

print("\n" + "=" * 65)
print("EVALUATION RUN SUMMARY")
print("=" * 65)

print("Total selected:", len(selected))
print("Completed:", len(results))
print("Remaining:", len(selected) - len(results))

if results:

    print(
        "Mean full-image Dice:",
        np.mean([
            r["full_image_metrics"]["dice"]
            for r in results
        ])
    )

    print(
        "Mean patch native Dice:",
        np.mean([
            r["patch_native_metrics"]["dice"]
            for r in results
        ])
    )

    print(
        "Mean patch common-grid Dice:",
        np.mean([
            r["patch_common_grid_metrics"]["dice"]
            for r in results
        ])
    )

print("Results saved:", result_path)

if len(results) == len(selected):
    print("EVALUATION COMPLETE")
else:
    print("PARTIAL RUN COMPLETE - RESUME AVAILABLE")

