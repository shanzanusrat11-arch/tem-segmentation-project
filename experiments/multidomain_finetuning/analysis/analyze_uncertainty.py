import json
import random
import math
import hashlib
from pathlib import Path
from statistics import mean
from collections import defaultdict

EXP = Path(__file__).resolve().parents[1]
OUT = EXP / "analysis"

SOURCE = EXP / "evaluation/full/image_results.json"

SEED = 42
N_BOOTSTRAP = 20000

DOMAINS = ("EMPS", "HRTEM", "Co3O4")
COMPARISONS = (("B", "A"), ("C", "A"), ("C", "B"), ("D", "A"), ("D", "B"), ("D", "C"))
METRICS = ("dice", "iou")

D_SOURCE = EXP.parent / "dinov2_segmentation/evaluation/full/image_results.json"
rows = json.loads(SOURCE.read_text()) + json.loads(D_SOURCE.read_text())

assert len(rows) == 1575

index = {
    (r["method"], r["image_id"]): r
    for r in rows
}

assert len(index) == 1575

def quantile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return values[lower]

    return (
        values[lower] * (upper - position)
        + values[upper] * (position - lower)
    )

def paired_groups(domain, newer, older, metric):
    groups = defaultdict(list)

    for r in rows:

        if r["dataset"] != domain:
            continue

        if r["method"] != newer:
            continue

        previous = index[(older, r["image_id"])]

        assert previous["group_id"] == r["group_id"]
        assert previous["dataset"] == domain

        groups[r["group_id"]].append(
            r[metric] - previous[metric]
        )

    return dict(sorted(groups.items()))

def group_summary(groups):
    return [
        {
            "group_id": name,
            "records": len(values),
            "mean_difference": mean(values),
            "improved": sum(v > 1e-12 for v in values),
            "worsened": sum(v < -1e-12 for v in values),
            "unchanged": sum(abs(v) <= 1e-12 for v in values),
        }
        for name, values in groups.items()
    ]

def record_weighted_mean(groups):
    return mean(
        value
        for values in groups.values()
        for value in values
    )

def group_balanced_mean(groups):
    return mean(mean(values) for values in groups.values())

def paired_group_bootstrap(groups):
    rng = random.Random(SEED)

    values = [
        mean(group)
        for group in groups.values()
    ]

    n = len(values)

    assert n == 99
    assert all(len(g) == 1 for g in groups.values())

    estimates = [
        mean(rng.choices(values, k=n))
        for _ in range(N_BOOTSTRAP)
    ]

    lower = quantile(estimates, 0.025)
    upper = quantile(estimates, 0.975)

    return {
        "estimate": mean(values),
        "ci95_lower": lower,
        "ci95_upper": upper,
        "bootstrap_resamples": N_BOOTSTRAP,
        "seed": SEED,
        "interval_includes_zero": lower <= 0 <= upper,
    }

output = {
    "source_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
    "dinov2_source_sha256": hashlib.sha256(D_SOURCE.read_bytes()).hexdigest(),
    "seed": SEED,
    "bootstrap_resamples": N_BOOTSTRAP,
    "confidence_level": 0.95,
    "limitations": [
        "Intervals are conditional on fixed trained checkpoints.",
        "Only one training seed was evaluated.",
        "EMPS group independence is assumed.",
        "HRTEM contains only two test source-folder groups.",
        "Co3O4 contains one inferred test parent group.",
        "No acquisition-level CI is reported for HRTEM or Co3O4.",
        "No inferential CI is reported for the overall macro score.",
        "Bootstrap intervals are exploratory and not multiplicity-adjusted.",
    ],
    "comparisons": {},
}

print("===== STATISTICAL UNCERTAINTY ANALYSIS =====")

for newer, older in COMPARISONS:

    name = newer + "_vs_" + older

    output["comparisons"][name] = {}

    print(f"\n===== {name} =====")

    for metric in METRICS:

        result = {"domains": {}}

        for domain in DOMAINS:

            groups = paired_groups(
                domain, newer, older, metric
            )

            expected = {
                "EMPS": 99,
                "HRTEM": 2,
                "Co3O4": 1,
            }[domain]

            assert len(groups) == expected

            record_mean = record_weighted_mean(groups)
            balanced_mean = group_balanced_mean(groups)

            domain_result = {
                "records": sum(
                    len(v) for v in groups.values()
                ),
                "groups": len(groups),
                "record_weighted_difference": record_mean,
                "group_balanced_difference": balanced_mean,
                "group_details": group_summary(groups),
            }

            if domain == "EMPS":

                ci = paired_group_bootstrap(groups)

                domain_result["bootstrap"] = ci

                print(
                    f"EMPS {metric:4s}: "
                    f"Delta={ci['estimate']:+.6f}, "
                    f"95% CI=[{ci['ci95_lower']:+.6f}, "
                    f"{ci['ci95_upper']:+.6f}], "
                    f"includes zero={ci['interval_includes_zero']}"
                )

            elif domain == "HRTEM":

                group_means = [
                    mean(v) for v in groups.values()
                ]

                domain_result["group_sensitivity"] = {
                    "minimum_group_difference": min(group_means),
                    "maximum_group_difference": max(group_means),
                    "both_groups_positive": all(
                        v > 0 for v in group_means
                    ),
                    "both_groups_negative": all(
                        v < 0 for v in group_means
                    ),
                    "confidence_interval": None,
                }

                print(
                    f"HRTEM {metric:4s}: "
                    f"record-weighted={record_mean:+.6f}, "
                    f"group-balanced={balanced_mean:+.6f}"
                )

                for group, values in groups.items():
                    print(
                        f"  {group}: "
                        f"n={len(values)}, "
                        f"Delta={mean(values):+.6f}"
                    )

            else:

                domain_result["confidence_interval"] = None

                print(
                    f"Co3O4 {metric:4s}: "
                    f"Delta={record_mean:+.6f}, "
                    "one parent group; descriptive only"
                )

            result["domains"][domain] = domain_result

        result["macro_record_weighted_difference"] = mean(
            result["domains"][d]["record_weighted_difference"]
            for d in DOMAINS
        )

        result["macro_group_balanced_difference"] = mean(
            result["domains"][d]["group_balanced_difference"]
            for d in DOMAINS
        )

        result["macro_confidence_interval"] = None

        print(
            f"Macro {metric:4s}: "
            f"record-weighted="
            f"{result['macro_record_weighted_difference']:+.6f}, "
            f"group-balanced="
            f"{result['macro_group_balanced_difference']:+.6f}"
        )

        output["comparisons"][name][metric] = result

paired = json.loads(
    (OUT / "paired_comparisons.json").read_text()
)

for name, comparison in output["comparisons"].items():

    for metric in METRICS:

        actual = comparison[metric][
            "macro_record_weighted_difference"
        ]

        expected = paired[name]["macro_delta_" + metric]

        assert abs(actual - expected) < 1e-12

path = OUT / "uncertainty_analysis.json"

path.write_text(
    json.dumps(output, indent=2, allow_nan=False) + "\n"
)

print("\n===== UNCERTAINTY ARTIFACT =====")
print(path.name)
print("Size:", path.stat().st_size, "bytes")

print("\n===== STATISTICAL UNCERTAINTY ANALYSIS PASSED =====")
