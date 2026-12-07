import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
HRTEM = EXP / "hrtem_combined_evaluation"


def load(path):
    return json.loads(path.read_text())


def mean(values):
    return statistics.mean(values)


# Archived EMPS GPU experiment
gpu = load(
    EXP / "gpu_100_epochs_checkpoint/artifacts/results.json"
)

# Archived EMPS CPU experiment
cpu = load(
    EXP / "cpu_30_epochs_checkpoint/artifacts/results.json"
)

assert cpu["epochs"] == 30
assert cpu["device"] == "cpu"

# Original HRTEM evaluation and derived statistics
combined = load(HRTEM / "combined_results_cpu.json")
stats = load(HRTEM / "analysis/statistical_summary.json")
uncertainty = load(
    HRTEM / "analysis/hrtem_figures/uncertainty.json"
)

rows = combined["individual_results"]

assert combined["complete"] is True
assert len(rows) == combined["completed_images"]
assert len(rows) == stats["held_out_images"]
assert len({r["image"] for r in rows}) == len(rows)

# Development pilot configurations
configs = [
    ("Full-image resizing", "hrtem_zero_shot_pilot",
     "pilot_results.json"),
    ("256-pixel patches", "hrtem_patch_pilot",
     "patch_results.json"),
    ("256-pixel overlapping patches",
     "hrtem_overlap_patch_pilot", "patch_results.json"),
    ("512-pixel patches", "hrtem_512_patch_pilot",
     "patch_results.json"),
    ("512-pixel overlapping patches",
     "hrtem_512_overlap_patch_pilot", "patch_results.json"),
    ("Multiscale overlapping patches",
     "hrtem_multiscale_patch_pilot", "patch_results.json"),
]

pilot = []
reference_images = None

for label, folder, filename in configs:
    data = load(EXP / folder / filename)
    records = data["individual_results"]

    assert len(records) == 9

    images = {r["image"] for r in records}
    assert len(images) == len(records)

    if reference_images is None:
        reference_images = images
    else:
        assert images == reference_images

    metrics = [
        r if filename == "pilot_results.json"
        else r["common_grid_metrics"]
        for r in records
    ]

    pilot.append({
        "configuration": label,
        "by_material": {
            material: {
                "dice": mean([
                    m["dice"]
                    for r, m in zip(records, metrics)
                    if r["material"] == material
                ]),
                "iou": mean([
                    m["iou"]
                    for r, m in zip(records, metrics)
                    if r["material"] == material
                ]),
            }
            for material in sorted({
                r["material"] for r in records
            })
        },
        "images": len(records),
        "dice": mean([m["dice"] for m in metrics]),
        "iou": mean([m["iou"] for m in metrics]),
    })

best_pilot = max(pilot, key=lambda r: r["dice"])

# Acquisition-group comparisons
groups = stats["by_acquisition_group"]

group_differences = {
    name: group["paired_dice"]["patch_minus_full"]["mean"]
    for name, group in groups.items()
}

# Runtime statistics from original image-level records
runtime = {}

for key in [
    "full_image_seconds",
    "patch_seconds",
    "total_seconds"
]:
    values = [r[key] for r in rows]

    runtime[key] = {
        "mean": mean(values),
        "median": statistics.median(values),
        "sum": sum(values),
        "min": min(values),
        "max": max(values),
    }

# Leave-one-group-out sensitivity
logo = uncertainty[
    "leave_one_group_out_image_weighted"
]

# Derived comparisons
unet = gpu["test_metrics"]["unet"]
otsu = gpu["test_metrics"]["classical_otsu_comparator"]

cpu_unet = cpu["test_metrics"]["unet"]

derived = {
    "gpu_cpu_dice_improvement_percent":
        100 * (unet["dice"] - cpu_unet["dice"])
        / cpu_unet["dice"],
    "gpu_otsu_dice_ratio": unet["dice"] / otsu["dice"],
    "au_percentage":
        100 * stats["material_counts"]["Au"] / len(rows),
    "groups_total": len(groups),
    "groups_patch_better":
        sum(v > 1e-10 for v in group_differences.values()),
    "groups_full_better":
        sum(v < -1e-10 for v in group_differences.values()),
    "groups_tied":
        sum(abs(v) <= 1e-10 for v in group_differences.values()),
    "logo_min": min(logo.values()),
    "logo_max": max(logo.values()),
    "total_patches": sum(r["patches"] for r in rows),
    "patch_runtime_ratio":
        runtime["patch_seconds"]["mean"]
        / runtime["full_image_seconds"]["mean"],
}

assert derived["total_patches"] == combined["total_patches"]

output = {
    "cpu": cpu["test_metrics"],
    "cpu_training": {
        "epochs": cpu["epochs"],
        "device": cpu["device"],
        "held_out_test_records":
            cpu["held_out_test_records"],
    },
    "gpu": gpu["test_metrics"],
    "gpu_training": {
        "epochs": gpu["epochs"],
        "best_epoch": gpu["best_epoch"],
        "threshold": gpu["prediction_threshold"],
        "held_out_test_records": gpu["held_out_test_records"],
    },
    "pilot": pilot,
    "best_pilot": best_pilot,
    "hrtem": stats,
    "uncertainty": uncertainty,
    "runtime": runtime,
    "derived": derived,
    "group_differences": group_differences,
}

destination = ROOT / "artifacts/phase1_report_data.json"
destination.parent.mkdir(parents=True, exist_ok=True)

temporary = destination.with_suffix(".tmp")

temporary.write_text(
    json.dumps(output, indent=2, allow_nan=False) + "\n"
)

temporary.replace(destination)

print("Phase I report data generated successfully.")
print("Output:", destination)
print("Held-out HRTEM images:", len(rows))
print("Pilot configurations:", len(pilot))
print("Best pilot:", best_pilot)
print("Derived statistics:")
print(json.dumps(derived, indent=2))
