import argparse
import ast
import gc
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from ncempy.io import dm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --------------------------------------------------
# 1. Paths and arguments
# --------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
args = parser.parse_args()

if args.limit is not None and args.limit < 1:
    raise ValueError("Limit must be positive")

evaluation = Path("experiments/hrtem_final_evaluation")
root = Path("experiments/gpu_100_epochs_checkpoint")

output = Path("/output")
output.mkdir(parents=True, exist_ok=True)

config_path = evaluation / "config.json"
manifest_path = evaluation / "manifest.json"
runner_path = evaluation / "run_final_evaluation.py"
architecture_path = root / "train_report.py"
checkpoint_path = root / "artifacts/best_model.pt"

config = json.loads(config_path.read_text())
manifest = json.loads(manifest_path.read_text())

report = json.loads(
    (evaluation / "final_results_cpu.json").read_text()
)

results = report["individual_results"]

assert report["complete"] is True
assert len(results) == 344
assert len({r["image"] for r in results}) == 344
assert config["configuration_frozen"] is True
assert config["fine_tuning"] is False

# --------------------------------------------------
# 2. Verify experiment identity
# --------------------------------------------------

def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

identity = report["identity"]

paths = {
    "checkpoint_sha256": checkpoint_path,
    "config_sha256": config_path,
    "manifest_sha256": manifest_path,
    "architecture_sha256": architecture_path,
    "script_sha256": runner_path
}

for key, path in paths.items():
    assert fingerprint(path) == identity[key], key

assert identity["device"] == "cpu"
assert identity["pilot_mode"] is False
assert identity["torch_version"] == str(torch.__version__)

print("Frozen experiment identity: VERIFIED")

# --------------------------------------------------
# 3. Load original trained model
# --------------------------------------------------

torch.set_num_threads(2)
device = torch.device("cpu")

tree = ast.parse(architecture_path.read_text())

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
        ast.Module(body=classes, type_ignores=[]),
        str(architecture_path),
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

assert float(
    checkpoint["prediction_threshold"]
) == config["threshold"]

model.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True
)

model.to(device)
model.eval()
model.requires_grad_(False)

print("Model checkpoint: VERIFIED")
print("Best epoch:", checkpoint["best_epoch"])

# --------------------------------------------------
# 4. Reuse original inference functions
# --------------------------------------------------

function_names = {
    "metrics",
    "load_image",
    "resize_mask",
    "full_image_inference",
    "axis_positions",
    "patch_inference"
}

runner_tree = ast.parse(runner_path.read_text())

functions = [
    node for node in runner_tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in function_names
]

assert {f.name for f in functions} == function_names

inference_namespace = {
    "np": np,
    "torch": torch,
    "Image": Image,
    "dm": dm,
    "model": model,
    "device": device,
    "image_root": Path("Data/Raw/HRTEM/images"),
    "label_root": Path("Data/Raw/HRTEM/labels"),
    "patch_size": config["extraction_size"],
    "stride": config["stride"],
    "batch_size": config["batch_size"],
    "threshold": config["threshold"],
    "minimum_weight": config["minimum_weight"]
}

exec(
    compile(
        ast.Module(body=functions, type_ignores=[]),
        str(runner_path),
        "exec"
    ),
    inference_namespace
)

metrics = inference_namespace["metrics"]
load_image = inference_namespace["load_image"]
resize_mask = inference_namespace["resize_mask"]

full_image_inference = inference_namespace[
    "full_image_inference"
]

patch_inference = inference_namespace[
    "patch_inference"
]

print("Original inference functions: LOADED")

# --------------------------------------------------
# 5. Systematic representative image selection
# --------------------------------------------------

groups = defaultdict(list)

for r in results:
    assert r["subset"] != "pilot"
    groups[r["acquisition_group"]].append(r)

assert len(groups) == 11

def full_dice(r):
    return r["full_image_metrics"]["dice"]

def patch_dice(r):
    return r["patch_common_grid_metrics"]["dice"]

def difference(r):
    return patch_dice(r) - full_dice(r)

selection = {}

for group, rows in sorted(groups.items()):

    median_difference = statistics.median(
        difference(r) for r in rows
    )

    best_full = min(
        rows,
        key=lambda r: (-full_dice(r), r["image"])
    )

    best_patch = min(
        rows,
        key=lambda r: (-patch_dice(r), r["image"])
    )

    typical = min(
        rows,
        key=lambda r: (
            abs(difference(r) - median_difference),
            r["image"]
        )
    )

    choices = [
        ("highest_full_dice", best_full),
        ("highest_patch_dice", best_patch),
        ("median_paired_difference", typical)
    ]

    for reason, r in choices:

        key = r["image"]

        if key not in selection:
            selection[key] = {
                "record": r,
                "selection_reasons": []
            }

        selection[key]["selection_reasons"].append(reason)

selected = list(selection.values())

assert len(selected) <= 33

pilot_images = {
    r["image"] for r in manifest["records"]
    if r["subset"] == "pilot"
}

assert not (
    set(selection) & pilot_images
)

selection_manifest = []

for i, item in enumerate(selected, start=1):

    r = item["record"]

    selection_manifest.append({
        "id": f"{i:02d}_{r['material']}",
        "image": r["image"],
        "mask": r["mask"],
        "material": r["material"],
        "acquisition_group": r["acquisition_group"],
        "subset": r["subset"],
        "selection_reasons": item["selection_reasons"],
        "full_dice": full_dice(r),
        "patch_common_dice": patch_dice(r),
        "patch_minus_full": difference(r)
    })

(output / "selection_manifest.json").write_text(
    json.dumps(selection_manifest, indent=2)
)

print("Acquisition groups:", len(groups))
print("Unique selected images:", len(selected))
print("Pilot overlap: 0")

# --------------------------------------------------
# 6. Metric reproduction checks
# --------------------------------------------------

def verify_metrics(actual, expected):

    assert actual.keys() == expected.keys()

    for key in actual:

        a = actual[key]
        b = expected[key]

        if a is None or b is None:
            assert a is None and b is None, key

        elif key in ["tp", "fp", "fn"]:
            assert a == b, key

        else:
            assert math.isclose(
                a,
                b,
                rel_tol=0,
                abs_tol=1e-10
            ), f"{key}: {a} != {b}"

# --------------------------------------------------
# 7. Error maps
# --------------------------------------------------

TP_COLOR = (0, 158, 115)
FP_COLOR = (213, 94, 0)
FN_COLOR = (86, 180, 233)

def error_map(prediction, mask):

    rgb = np.zeros(
        (*mask.shape, 3),
        dtype=np.uint8
    )

    rgb[prediction & mask] = TP_COLOR
    rgb[prediction & ~mask] = FP_COLOR
    rgb[~prediction & mask] = FN_COLOR

    return rgb

def save_mask(mask, path):

    Image.fromarray(
        mask.astype(np.uint8) * 255
    ).save(path)

# --------------------------------------------------
# 8. Generate visualizations
# --------------------------------------------------

to_process = (
    selected[:args.limit]
    if args.limit is not None
    else selected
)

verified = []

for i, item in enumerate(to_process, start=1):

    r = item["record"]

    identifier = f"{i:02d}_{r['material']}"

    print("\n" + "=" * 65)
    print(f"Image {i}/{len(to_process)}")
    print("Identifier:", identifier)
    print("Image:", r["image"])
    print("Selection:", item["selection_reasons"])

    image8, mask = load_image(r)

    assert image8.shape == (
        r["height"], r["width"]
    )

    small_mask = resize_mask(mask)

    full_prediction = full_image_inference(image8)

    patch_prediction, patches = patch_inference(image8)

    assert patches == r["patches"]

    small_patch = resize_mask(patch_prediction)

    full_metrics = metrics(
        full_prediction, small_mask
    )

    native_metrics = metrics(
        patch_prediction, mask
    )

    common_metrics = metrics(
        small_patch, small_mask
    )

    verify_metrics(
        full_metrics,
        r["full_image_metrics"]
    )

    verify_metrics(
        native_metrics,
        r["patch_native_metrics"]
    )

    verify_metrics(
        common_metrics,
        r["patch_common_grid_metrics"]
    )

    print("All original metrics reproduced: PASS")

    small_image = np.asarray(
        Image.fromarray(image8).resize(
            (256, 256),
            Image.Resampling.BILINEAR
        )
    )

    full_error = error_map(
        full_prediction, small_mask
    )

    patch_error = error_map(
        small_patch, small_mask
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(12, 10)
    )

    panels = [
        (
            small_image,
            "(a) TEM image (resized)",
            "gray"
        ),
        (
            small_mask,
            "(b) Ground truth",
            "gray"
        ),
        (
            full_prediction,
            f"(c) Full image | Dice = {full_metrics['dice']:.3f}",
            "gray"
        ),
        (
            small_patch,
            f"(d) Patch | Dice = {common_metrics['dice']:.3f}",
            "gray"
        ),
        (
            full_error,
            "(e) Full-image errors",
            None
        ),
        (
            patch_error,
            "(f) Patch errors",
            None
        )
    ]

    for ax, (data, title, cmap) in zip(
        axes.flat, panels
    ):

        if cmap == "gray":

            ax.imshow(
                data,
                cmap="gray",
                vmin=0,
                vmax=255 if data.dtype == np.uint8 else 1,
                interpolation="nearest"
            )

        else:

            ax.imshow(
                data,
                interpolation="nearest"
            )

        ax.set_title(title, fontsize=11, pad=10)
        ax.axis("off")

    legend = [
        Patch(
            color=np.array(TP_COLOR) / 255,
            label="True positive"
        ),
        Patch(
            color=np.array(FP_COLOR) / 255,
            label="False positive"
        ),
        Patch(
            color=np.array(FN_COLOR) / 255,
            label="False negative"
        ),
        Patch(
            color="black",
            label="True negative"
        )
    ]

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10
    )

    fig.suptitle(
        r["acquisition_group"] + "\n"
        + Path(r["image"]).name,
        fontsize=12
    )

    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        bottom=0.09,
        top=0.88,
        wspace=0.12,
        hspace=0.25
    )

    figure_path = output / f"{identifier}_comparison.png"

    fig.savefig(
        figure_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    save_mask(
        mask,
        output / f"{identifier}_native_ground_truth.png"
    )

    save_mask(
        patch_prediction,
        output / f"{identifier}_native_patch_prediction.png"
    )

    save_mask(
        full_prediction,
        output / f"{identifier}_full_prediction_256.png"
    )

    verified.append({
        "id": identifier,
        "image": r["image"],
        "metrics_reproduced": True,
        "full_image_dice": full_metrics["dice"],
        "patch_native_dice": native_metrics["dice"],
        "patch_common_dice": common_metrics["dice"],
        "figure": figure_path.name
    })

    (output / "visualization_verification.json").write_text(
        json.dumps({
            "selected_images": len(selected),
            "requested_images": len(to_process),
            "verified_images": len(verified),
            "complete": len(verified) == len(to_process),
            "full_selection_complete": len(verified) == len(selected),
            "results": verified
        }, indent=2)
    )

    print("Figure saved:", figure_path.name)

    del image8, mask, small_mask
    del full_prediction, patch_prediction
    del small_patch, small_image
    del full_error, patch_error
    del panels, fig, axes

    gc.collect()

print("\n" + "=" * 65)
print("VISUALIZATION RUN SUMMARY")
print("=" * 65)
print("Acquisition groups:", len(groups))
print("Unique selected images:", len(selected))
print("Requested images:", len(to_process))
print("Verified images:", len(verified))
print("All requested metrics reproduced: PASS")
print("VISUALIZATION COMPLETE")

