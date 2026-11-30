import ast
import gc
import json
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from ncempy.io import dm

torch.set_num_threads(2)

root = Path("experiments/gpu_100_epochs_checkpoint")
evaluation = Path("experiments/hrtem_final_evaluation")

config = json.loads(
    (evaluation / "config.json").read_text()
)

previous = json.loads(
    Path(
        "experiments/hrtem_zero_shot_pilot/"
        "pilot_results.json"
    ).read_text()
)

checkpoint_path = root / "artifacts/best_model.pt"

# Verify checkpoint identity.
expected_hash = (
    evaluation / "checkpoint.sha256"
).read_text().split()[0]

actual_hash = hashlib.sha256(
    checkpoint_path.read_bytes()
).hexdigest()

assert actual_hash == expected_hash, (
    "Checkpoint fingerprint mismatch"
)

print("Checkpoint fingerprint: VERIFIED")

# Recover original model architecture.
tree = ast.parse(
    (root / "train_report.py").read_text()
)

classes = [
    node for node in tree.body
    if isinstance(node, ast.ClassDef)
]

namespace = {
    "torch": torch,
    "nn": nn
}

exec(
    compile(
        ast.Module(
            body=classes,
            type_ignores=[]
        ),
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

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.eval()
model.requires_grad_(False)

threshold = float(
    checkpoint["prediction_threshold"]
)

assert threshold == config["threshold"]

assert int(checkpoint["best_epoch"]) == (
    config["best_epoch"]
)

size = config["model_input_size"]

assert size == 256

print("Best epoch:", checkpoint["best_epoch"])
print("Frozen threshold:", threshold)

image_root = Path("Data/Raw/HRTEM/images")
label_root = Path("Data/Raw/HRTEM/labels")


def metrics(prediction, mask):

    tp = int(
        np.logical_and(prediction, mask).sum()
    )

    fp = int(
        np.logical_and(prediction, ~mask).sum()
    )

    fn = int(
        np.logical_and(~prediction, mask).sum()
    )

    d = 2 * tp + fp + fn
    u = tp + fp + fn

    return {
        "dice": 2 * tp / d if d else 1.0,
        "iou": tp / u if u else 1.0,
        "precision": (
            tp / (tp + fp) if tp + fp else None
        ),
        "recall": (
            tp / (tp + fn) if tp + fn else None
        ),
        "true_foreground_fraction": float(
            mask.mean()
        ),
        "predicted_foreground_fraction": float(
            prediction.mean()
        )
    }


print("\nFULL-IMAGE REPRODUCTION TEST")
print("=" * 65)

results = []
all_passed = True

for old in previous["individual_results"]:

    relative = Path(old["image"])
    material = old["material"]

    image_path = image_root / relative

    label_path = (
        label_root / relative.parent
        / (image_path.stem + "_label.png")
    )

    print("\nProcessing:", image_path.name,
          flush=True)

    image = np.asarray(
        dm.dmReader(str(image_path))["data"],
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

    # Same normalization as overlapping patch pilot.
    image8 = np.rint(
        np.clip(
            (image - lo) / (hi - lo),
            0,
            1
        ) * 255
    ).astype(np.uint8)

    del image
    gc.collect()

    with Image.open(label_path) as lab:
        label = np.asarray(lab)

    if label.shape != image8.shape:
        raise ValueError(
            "Image and mask shape mismatch"
        )

    if not np.isin(label, [0, 255]).all():
        raise ValueError("Expected binary mask")

    # Full-image resizing.
    small_image = np.asarray(
        Image.fromarray(image8).resize(
            (size, size),
            Image.Resampling.BILINEAR
        )
    )

    small_mask = np.asarray(
        Image.fromarray(label).resize(
            (size, size),
            Image.Resampling.NEAREST
        )
    ) > 0

    tensor = torch.from_numpy(
        small_image.astype(np.float32) / 255.0
    )[None, None]

    with torch.inference_mode():

        probability = torch.sigmoid(
            model(tensor)
        )[0, 0].numpy()

    prediction = probability >= threshold

    current = metrics(
        prediction,
        small_mask
    )

    comparisons = {}

    for key, actual in current.items():

        expected = old[key]

        if expected is None or actual is None:

            matched = (
                expected is None
                and actual is None
            )

        else:

            matched = math.isclose(
                actual,
                expected,
                rel_tol=0.0,
                abs_tol=1e-8
            )

        comparisons[key] = {
            "expected": expected,
            "actual": actual,
            "matched": matched
        }

    passed = all(
        item["matched"]
        for item in comparisons.values()
    )

    all_passed = all_passed and passed

    print(f"Expected Dice: {old['dice']:.10f}")
    print(f"Actual Dice:   {current['dice']:.10f}")

    print(f"Expected IoU:  {old['iou']:.10f}")
    print(f"Actual IoU:    {current['iou']:.10f}")

    print("Result:", "PASS" if passed else "FAIL")

    if not passed:

        for key, item in comparisons.items():

            if not item["matched"]:
                print("Mismatch:", key, item)

    results.append({
        "material": material,
        "image": relative.as_posix(),
        "passed": passed,
        "comparisons": comparisons
    })

    del image8, label
    del small_image, small_mask
    del tensor, probability, prediction

    gc.collect()

report = {
    "experiment": "Full-image pilot reproduction",
    "checkpoint_sha256": actual_hash,
    "threshold": threshold,
    "images_tested": len(results),
    "images_passed": sum(
        r["passed"] for r in results
    ),
    "all_passed": all_passed,
    "individual_results": results
}

output = Path("/output")

output.mkdir(
    parents=True,
    exist_ok=True
)

path = output / "full_image_verification.json"

path.write_text(
    json.dumps(report, indent=2) + "\n"
)

print("\n" + "=" * 65)
print("REPRODUCTION TEST SUMMARY")
print("=" * 65)

print("Images tested:", len(results))

print("Images passed:", sum(
    r["passed"] for r in results
))

print("Mean reproduced Dice:", np.mean([
    r["comparisons"]["dice"]["actual"]
    for r in results
]))

print("Results saved:", path)

if not all_passed:
    raise SystemExit(
        "REPRODUCTION TEST FAILED"
    )

print("ALL REPRODUCTION CHECKS PASSED")

