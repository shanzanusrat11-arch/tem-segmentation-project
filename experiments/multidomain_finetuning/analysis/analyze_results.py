import csv
import json
import math
from pathlib import Path
from statistics import mean, median, stdev
from collections import Counter

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "analysis"

METHODS = ("A", "B", "C", "D", "background", "otsu", "identity")
DOMAINS = ("EMPS", "HRTEM", "Co3O4")

rows = json.loads(
    (EXP / "evaluation/full/image_results.json").read_text()
)

reference = json.loads(
    (EXP / "evaluation/full/summary.json").read_text()
)

D_EXP = EXP.parent / "dinov2_segmentation"
rows += json.loads((D_EXP / "evaluation/full/image_results.json").read_text())
reference["methods"].update(json.loads((D_EXP / "evaluation/full/summary.json").read_text())["methods"])
assert len(rows) == 1575

index = {
    (r["method"], r["image_id"]): r
    for r in rows
}

assert len(index) == 1575

def quantile(values, q):
    values = sorted(values)
    if not values:
        return None

    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)

    return (
        values[lower] * (upper - position)
        + values[upper] * (position - lower)
        if lower != upper
        else values[lower]
    )

def describe(values):
    values = [float(v) for v in values if v is not None]

    if not values:
        return {"n": 0}

    return {
        "n": len(values),
        "mean": mean(values),
        "median": median(values),
        "std": stdev(values) if len(values) > 1 else None,
        "minimum": min(values),
        "q1": quantile(values, 0.25),
        "q3": quantile(values, 0.75),
        "maximum": max(values),
    }

def divide(a, b):
    return a / b if b else None

def write_json(filename, data):
    (OUT / filename).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )

def confusion(records):
    counts = {
        k: sum(r[k] for r in records)
        for k in ("tp", "fp", "fn", "tn")
    }

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    tn = counts["tn"]

    return {
        "counts": counts,
        "row_normalized": [
            [divide(tn, tn + fp), divide(fp, tn + fp)],
            [divide(fn, fn + tp), divide(tp, fn + tp)],
        ],
        "pooled_dice": divide(2 * tp, 2 * tp + fp + fn),
        "pooled_iou": divide(tp, tp + fp + fn),
        "pooled_precision": divide(tp, tp + fp),
        "pooled_recall": divide(tp, tp + fn),
    }

metrics = (
    "dice",
    "iou",
    "precision",
    "recall",
    "true_foreground",
    "predicted_foreground",
    "inference_seconds",
)

summary = {}

print("===== DESCRIPTIVE STATISTICS =====")

for method in METHODS:

    summary[method] = {"domains": {}}

    for domain in DOMAINS:

        selected = [
            r for r in rows
            if r["method"] == method
            and r["dataset"] == domain
        ]

        assert len(selected) == {
            "EMPS": 99,
            "HRTEM": 62,
            "Co3O4": 64,
        }[domain]

        stats = {
            key: describe([r[key] for r in selected])
            for key in metrics
        }

        stats["foreground_bias"] = describe([
            r["predicted_foreground"] - r["true_foreground"]
            for r in selected
        ])

        stats["confusion"] = confusion(selected)

        stats["records"] = len(selected)

        stats["groups"] = len({
            r["group_id"] for r in selected
        })

        stats["empty_predictions"] = sum(
            r["tp"] + r["fp"] == 0 for r in selected
        )

        stats["total_inference_seconds"] = sum(
            r["inference_seconds"] for r in selected
        )

        summary[method]["domains"][domain] = stats

        expected = reference["methods"][method]["domains"][domain]

        assert abs(
            stats["dice"]["mean"] - expected["dice"]
        ) < 1e-12

        assert abs(
            stats["iou"]["mean"] - expected["iou"]
        ) < 1e-12

        if method in ("A", "B", "C", "D"):
            print(
                f"{method} {domain:7s} "
                f"Dice={stats['dice']['mean']:.6f} "
                f"Median={stats['dice']['median']:.6f} "
                f"SD={stats['dice']['std']:.6f}"
            )

    for metric in ("dice", "iou"):
        summary[method]["macro_" + metric] = mean(
            summary[method]["domains"][d][metric]["mean"]
            for d in DOMAINS
        )

        assert abs(
            summary[method]["macro_" + metric]
            - reference["methods"][method]["macro_" + metric]
        ) < 1e-12

write_json("descriptive_statistics.json", summary)

print("\n===== PAIRED MODEL COMPARISONS =====")

comparisons = {}

for newer, older in (("B", "A"), ("C", "A"), ("C", "B"), ("D", "A"), ("D", "B"), ("D", "C")):

    name = newer + "_vs_" + older

    comparisons[name] = {"domains": {}}

    for domain in DOMAINS:

        selected = [
            r for r in rows
            if r["method"] == newer
            and r["dataset"] == domain
        ]

        result = {}

        for metric in ("dice", "iou"):

            differences = [
                r[metric] - index[
                    (older, r["image_id"])
                ][metric]
                for r in selected
            ]

            tolerance = 1e-12

            result[metric] = {
                **describe(differences),
                "improved": sum(
                    v > tolerance for v in differences
                ),
                "worsened": sum(
                    v < -tolerance for v in differences
                ),
                "unchanged": sum(
                    abs(v) <= tolerance for v in differences
                ),
            }

            assert sum(
                result[metric][k]
                for k in ("improved", "worsened", "unchanged")
            ) == len(selected)

        comparisons[name]["domains"][domain] = result

        d = result["dice"]

        print(
            f"{name:8s} {domain:7s} "
            f"Delta Dice={d['mean']:+.6f} "
            f"Improved={d['improved']} "
            f"Worsened={d['worsened']} "
            f"Tied={d['unchanged']}"
        )

    for metric in ("dice", "iou"):

        comparisons[name]["macro_delta_" + metric] = mean(
            comparisons[name]["domains"][d][metric]["mean"]
            for d in DOMAINS
        )

write_json("paired_comparisons.json", comparisons)

print("\n===== SOURCE-GROUP STATISTICS =====")

group_rows = []

for domain in DOMAINS:

    groups = sorted({
        r["group_id"] for r in rows
        if r["dataset"] == domain
    })

    print(f"{domain}: {len(groups)} test groups")

    for group in groups:

        for method in METHODS:

            selected = [
                r for r in rows
                if r["dataset"] == domain
                and r["group_id"] == group
                and r["method"] == method
            ]

            group_rows.append({
                "dataset": domain,
                "group_id": group,
                "method": method,
                "records": len(selected),
                "mean_dice": mean(r["dice"] for r in selected),
                "mean_iou": mean(r["iou"] for r in selected),
                "mean_true_foreground": mean(
                    r["true_foreground"] for r in selected
                ),
                "mean_predicted_foreground": mean(
                    r["predicted_foreground"] for r in selected
                ),
            })

write_json("group_statistics.json", group_rows)

def write_csv(filename, records):
    fields = sorted({
        key for r in records for key in r
    })

    with (OUT / filename).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

write_csv("image_level_metrics.csv", rows)
write_csv("group_level_metrics.csv", group_rows)

print("\n===== DOMAIN-BALANCED SUMMARY =====")

for method in METHODS:

    print(
        f"{method:12s} "
        f"Dice={summary[method]['macro_dice']:.6f} "
        f"IoU={summary[method]['macro_iou']:.6f}"
    )

print("\n===== GENERATED ANALYSIS FILES =====")

for name in (
    "descriptive_statistics.json",
    "paired_comparisons.json",
    "group_statistics.json",
    "image_level_metrics.csv",
    "group_level_metrics.csv",
):
    path = OUT / name
    print(f"{name}: {path.stat().st_size:,} bytes")

print("\n===== DESCRIPTIVE STATISTICAL ANALYSIS PASSED =====")
