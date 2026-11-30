import json
import csv
import statistics
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

report = json.loads(
    (ROOT / "combined_results_cpu.json").read_text()
)

pilot_report = json.loads(
    (ROOT.parent / "hrtem_final_evaluation" / "pilot_reproduction_cpu.json").read_text()
)

results = report["individual_results"]
pilot_results = pilot_report["individual_results"]

assert report["complete"] is True
assert len(results) == 398
assert len(pilot_results) == 9

METHODS = {
    "full_image": "full_image_metrics",
    "patch_native": "patch_native_metrics",
    "patch_common": "patch_common_grid_metrics"
}

METRICS = [
    "dice",
    "iou",
    "precision",
    "recall",
    "true_foreground_fraction",
    "predicted_foreground_fraction"
]


def describe(values):

    values = [
        v for v in values
        if v is not None
    ]

    if not values:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q1": None,
            "q3": None,
            "min": None,
            "max": None
        }

    if len(values) > 1:

        q1, _, q3 = statistics.quantiles(
            values,
            n=4,
            method="inclusive"
        )

    else:

        q1 = q3 = values[0]

    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.pstdev(values),
        "median": statistics.median(values),
        "q1": q1,
        "q3": q3,
        "min": min(values),
        "max": max(values)
    }


def summarize(rows):

    summary = {
        "images": len(rows),
        "methods": {}
    }

    for name, key in METHODS.items():

        metrics = {
            metric: describe([
                r[key][metric]
                for r in rows
            ])
            for metric in METRICS
        }

        empty_predictions = sum(
            r[key]["tp"] + r[key]["fp"] == 0
            for r in rows
        )

        empty_ground_truth = sum(
            r[key]["tp"] + r[key]["fn"] == 0
            for r in rows
        )

        zero_dice = sum(
            r[key]["dice"] == 0
            for r in rows
        )

        summary["methods"][name] = {
            "metrics": metrics,
            "empty_predictions": empty_predictions,
            "empty_prediction_fraction":
                empty_predictions / len(rows),
            "empty_ground_truth": empty_ground_truth,
            "zero_dice": zero_dice
        }

    differences = [
        r["patch_common_grid_metrics"]["dice"]
        - r["full_image_metrics"]["dice"]
        for r in rows
    ]

    tolerance = 1e-10

    summary["paired_dice"] = {
        "patch_minus_full": describe(differences),
        "patch_wins": sum(
            d > tolerance for d in differences
        ),
        "full_wins": sum(
            d < -tolerance for d in differences
        ),
        "ties": sum(
            abs(d) <= tolerance for d in differences
        )
    }

    return summary


def group_by(rows, field):

    groups = defaultdict(list)

    for r in rows:
        groups[r[field]].append(r)

    return {
        name: summarize(group)
        for name, group in sorted(groups.items())
    }


material_summary = group_by(
    results, "material"
)

subset_summary = group_by(
    results, "subset"
)

group_summary = group_by(
    results, "acquisition_group"
)

pilot_material_summary = group_by(
    pilot_results, "material"
)

subset_material_groups = defaultdict(list)

for r in results:

    key = (
        r["subset"]
        + " | "
        + r["material"]
    )

    subset_material_groups[key].append(r)

subset_material_summary = {
    key: summarize(rows)
    for key, rows in sorted(
        subset_material_groups.items()
    )
}


def macro_average(groups):

    output = {}

    for method in METHODS:

        output[method] = {}

        for metric in METRICS:

            values = [
                group["methods"][method]
                ["metrics"][metric]["mean"]
                for group in groups.values()
            ]

            valid = [
                v for v in values
                if v is not None
            ]

            output[method][metric] = {
                "mean": (
                    statistics.mean(valid)
                    if valid else None
                ),
                "valid_groups": len(valid),
                "total_groups": len(groups)
            }

    return output


analysis = {
    "held_out_images": len(results),
    "pilot_images": len(pilot_results),
    "material_counts": dict(Counter(
        r["material"] for r in results
    )),
    "subset_counts": dict(Counter(
        r["subset"] for r in results
    )),
    "overall": summarize(results),
    "pilot_overall": summarize(pilot_results),
    "by_material": material_summary,
    "pilot_by_material": pilot_material_summary,
    "by_subset": subset_summary,
    "by_acquisition_group": group_summary,
    "by_subset_and_material": subset_material_summary,
    "material_macro_average":
        macro_average(material_summary),
    "acquisition_group_macro_average":
        macro_average(group_summary)
}

json_path = OUTPUT / "statistical_summary.json"

json_path.write_text(
    json.dumps(
        analysis,
        indent=2,
        allow_nan=False
    )
)

# Export individual image metrics to CSV

csv_rows = []

for r in results:

    row = {
        "image": r["image"],
        "mask": r["mask"],
        "material": r["material"],
        "subset": r["subset"],
        "acquisition_group": r["acquisition_group"],
        "height": r["height"],
        "width": r["width"],
        "patches": r["patches"],
        "total_seconds": r["total_seconds"]
    }

    for name, key in METHODS.items():

        for metric in METRICS:

            row[f"{name}_{metric}"] = (
                r[key][metric]
            )

        for metric in ["tp", "fp", "fn"]:

            row[f"{name}_{metric}"] = (
                r[key][metric]
            )

        row[f"{name}_empty_prediction"] = (
            r[key]["tp"] + r[key]["fp"] == 0
        )

    row["paired_dice_difference"] = (
        r["patch_common_grid_metrics"]["dice"]
        - r["full_image_metrics"]["dice"]
    )

    csv_rows.append(row)

csv_path = OUTPUT / "image_level_metrics.csv"

with csv_path.open("w", newline="") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(csv_rows[0])
    )

    writer.writeheader()
    writer.writerows(csv_rows)

# Terminal summaries

def print_summary(name, summary):

    print("\n" + name)
    print("-" * 65)
    print("Images:", summary["images"])

    for method, data in summary["methods"].items():

        metrics = data["metrics"]

        print("\nMethod:", method)

        for metric in [
            "dice",
            "iou",
            "precision",
            "recall"
        ]:

            stat = metrics[metric]

            if stat["mean"] is not None:

                print(
                    f"  {metric:10s}"
                    f" mean={stat['mean']:.6f}"
                    f" std={stat['std']:.6f}"
                    f" median={stat['median']:.6f}"
                    f" n={stat['n']}"
                )

            else:

                print(f"  {metric}: undefined")

        print(
            "  Empty predictions:",
            data["empty_predictions"]
        )

        print(
            "  Empty ground truth:",
            data["empty_ground_truth"]
        )

        print(
            "  Zero Dice:",
            data["zero_dice"]
        )

    paired = summary["paired_dice"]

    print("\nPaired Dice comparison:")
    print("  Patch wins:", paired["patch_wins"])
    print("  Full-image wins:", paired["full_wins"])
    print("  Ties:", paired["ties"])

    print(
        "  Mean patch-minus-full difference:",
        round(
            paired["patch_minus_full"]["mean"],
            6
        )
    )


print("=" * 65)
print("HRTEM STATISTICAL ANALYSIS")
print("=" * 65)

print_summary(
    "OVERALL HELD-OUT PERFORMANCE",
    analysis["overall"]
)

print("\n" + "=" * 65)
print("MATERIAL-WISE PERFORMANCE")
print("=" * 65)

for material, summary in material_summary.items():

    print_summary(material, summary)

print("\n" + "=" * 65)
print("SUBSET-WISE PERFORMANCE")
print("=" * 65)

for subset, summary in subset_summary.items():

    print_summary(subset, summary)

print("\n" + "=" * 65)
print("SUBSET AND MATERIAL PERFORMANCE")
print("=" * 65)

for name, summary in subset_material_summary.items():

    print_summary(name, summary)

print("\n" + "=" * 65)
print("ACQUISITION-GROUP PERFORMANCE")
print("=" * 65)

for name, summary in group_summary.items():

    full = summary["methods"]["full_image"]
    patch = summary["methods"]["patch_common"]

    print("\nGroup:", name)
    print("Images:", summary["images"])

    print(
        "Full-image mean Dice:",
        round(full["metrics"]["dice"]["mean"], 6)
    )

    print(
        "Patch common-grid mean Dice:",
        round(patch["metrics"]["dice"]["mean"], 6)
    )

    print(
        "Patch-minus-full Dice:",
        round(
            summary["paired_dice"]
            ["patch_minus_full"]["mean"],
            6
        )
    )

print("\n" + "=" * 65)
print("MATERIAL-BALANCED MACRO AVERAGES")
print("=" * 65)

for method, metrics in analysis[
    "material_macro_average"
].items():

    print("\nMethod:", method)

    for metric in ["dice", "iou", "precision", "recall"]:

        print(metric, metrics[metric]["mean"])

print("\n" + "=" * 65)
print("ACQUISITION-GROUP MACRO AVERAGES")
print("=" * 65)

for method, metrics in analysis[
    "acquisition_group_macro_average"
].items():

    print("\nMethod:", method)

    for metric in ["dice", "iou", "precision", "recall"]:

        print(metric, metrics[metric]["mean"])

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("=" * 65)

print("JSON:", json_path)
print("CSV:", csv_path)
print("CSV rows:", len(csv_rows))

