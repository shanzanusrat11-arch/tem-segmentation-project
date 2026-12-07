"""Build validated, machine-readable scientific report data."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]

BASE = ROOT / "experiments/multidomain_finetuning"

DOMAINS = ["EMPS", "HRTEM", "Co3O4"]

LABELS = {
    "A": "Original EMPS U-Net",
    "B": "EMPS-only fine-tuned U-Net",
    "C": "Multi-domain fine-tuned U-Net",
    "D": "DINOv2 with CNN decoder",
    "background": "All-background baseline",
    "otsu": "Otsu thresholding",
    "identity": "Ground-truth identity control",
}

EXPECTED_COUNTS = {
    "EMPS": 99,
    "HRTEM": 62,
    "Co3O4": 64,
}

sources = {}


def read_json(path):
    raw = path.read_bytes()

    sources[str(path.relative_to(ROOT))] = (
        hashlib.sha256(raw).hexdigest()
    )

    return json.loads(raw)


def close(a, b):
    return math.isclose(
        a, b, rel_tol=1e-9, abs_tol=1e-9
    )


def compare(new, old):
    delta = new - old

    return {
        "absolute_difference": delta,
        "percentage_point_difference": 100 * delta,
        "relative_percent": (
            100 * delta / old if old != 0 else None
        ),
        "direction": (
            "unchanged" if close(new, old)
            else "higher" if delta > 0
            else "lower"
        ),
    }


def winners(models, metric, domain=None):
    scores = {
        name: (
            info[metric] if domain is None
            else info["domains"][domain][metric]
        )
        for name, info in models.items()
    }

    best = max(scores.values())

    return {
        "models": [
            name for name, score in scores.items()
            if close(score, best)
        ],
        "score": best,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/report_data.json",
    )

    args = parser.parse_args()

    evaluation = read_json(
        BASE / "evaluation/full/summary.json"
    )

    descriptive = read_json(
        BASE / "analysis/descriptive_statistics.json"
    )

    paired = read_json(
        BASE / "analysis/paired_comparisons.json"
    )

    uncertainty = read_json(
        BASE / "analysis/uncertainty_analysis.json"
    )

    training_b = read_json(
        BASE / "runs/full_emps_control/summary.json"
    )

    training_c = read_json(
        BASE / "runs/full/summary.json"
    )

    assert evaluation["mode"] == "full"
    assert evaluation["split"] == "test"
    assert evaluation["checkpoints_unchanged"]

    assert evaluation["records"] == sum(
        EXPECTED_COUNTS.values()
    )

    dino = ROOT / "experiments/dinov2_segmentation"
    evaluation_d = read_json(dino / "evaluation/full/summary.json")
    training_d = read_json(dino / "runs/full/summary.json")
    config_d = read_json(dino / "runs/full/config.json")
    assert evaluation_d["mode"] == "full" and evaluation_d["split"] == "test"
    assert evaluation_d["records"] == evaluation["records"]
    assert evaluation_d["checkpoints_unchanged"]
    assert training_d["encoder_unchanged"]
    assert training_d["original_checkpoints_unchanged"]
    methods = {}

    for name in [
        "A", "B", "C", "D",
        "background", "otsu", "identity"
    ]:
        reference = (evaluation_d if name == "D" else evaluation)["methods"][name]
        stats = descriptive[name]

        domains = {}

        for domain in DOMAINS:
            d = stats["domains"][domain]

            assert d["records"] == EXPECTED_COUNTS[domain]

            domains[domain] = {
                "records": d["records"],
                "groups": d["groups"],
                "dice": d["dice"]["mean"],
                "iou": d["iou"]["mean"],
                "precision": d["precision"].get("mean"),
                "recall": d["recall"].get("mean"),
                "true_foreground": (
                    d["true_foreground"]["mean"]
                ),
                "predicted_foreground": (
                    d["predicted_foreground"]["mean"]
                ),
                "dice_distribution": d["dice"],
                "iou_distribution": d["iou"],
                "confusion": d["confusion"],
                "empty_predictions": d["empty_predictions"],
                "inference_seconds": d["inference_seconds"],
            }

            for metric in ["dice", "iou"]:
                value = domains[domain][metric]
                assert 0 <= value <= 1

        macro_dice = mean(
            d["dice"] for d in domains.values()
        )

        macro_iou = mean(
            d["iou"] for d in domains.values()
        )

        assert close(macro_dice, reference["macro_dice"])
        assert close(macro_iou, reference["macro_iou"])

        assert close(macro_dice, stats["macro_dice"])
        assert close(macro_iou, stats["macro_iou"])

        methods[name] = {
            "label": LABELS[name],
            "domains": domains,
            "macro_dice": macro_dice,
            "macro_iou": macro_iou,
        }

        print(
            f"{name}: Dice={macro_dice:.6f}, "
            f"IoU={macro_iou:.6f}"
        )

    assert close(methods["identity"]["macro_dice"], 1)
    assert close(methods["identity"]["macro_iou"], 1)

    models = {
        name: methods[name]
        for name in ["A", "B", "C", "D"]
    }

    comparisons = {}

    for new, old in [
        ("B", "A"),
        ("C", "A"),
        ("C", "B"),
        ("D", "A"),
        ("D", "B"),
        ("D", "C"),
    ]:
        key = f"{new}_vs_{old}"

        comparisons[key] = {
            "macro_dice": compare(
                models[new]["macro_dice"],
                models[old]["macro_dice"],
            ),
            "macro_iou": compare(
                models[new]["macro_iou"],
                models[old]["macro_iou"],
            ),
            "domains": {
                domain: {
                    metric: compare(
                        models[new]["domains"][domain][metric],
                        models[old]["domains"][domain][metric],
                    )
                    for metric in ["dice", "iou"]
                }
                for domain in DOMAINS
            },
        }

        for metric in ["dice", "iou"]:
            calculated = comparisons[key][
                f"macro_{metric}"
            ]["absolute_difference"]

            assert close(
                calculated,
                paired[key][f"macro_delta_{metric}"]
            )

            assert close(
                calculated,
                uncertainty["comparisons"][key][metric][
                    "macro_record_weighted_difference"
                ]
            )

    ranking = {
        "macro_dice": winners(models, "macro_dice"),
        "macro_iou": winners(models, "macro_iou"),
        "domains": {
            domain: {
                metric: winners(models, metric, domain)
                for metric in ["dice", "iou"]
            }
            for domain in DOMAINS
        },
    }

    best = ranking["macro_dice"]
    best_labels = ", ".join(
        LABELS[name] for name in best["models"]
    )

    conclusion = (
        f"The highest observed held-out macro Dice "
        f"was {best['score']:.4f}, achieved by "
        f"{best_labels}. "
    )

    for domain in DOMAINS:
        result = comparisons["C_vs_B"]["domains"][domain]["dice"]

        delta = result["absolute_difference"]

        if result["direction"] == "unchanged":
            conclusion += (
                f"On {domain}, Models B and C "
                f"had equivalent numerical mean Dice "
                f"within the comparison tolerance. "
            )
        else:
            conclusion += (
                f"On {domain}, Model C achieved "
                f"{result['direction']} mean Dice "
                f"than Model B by {abs(delta):.4f}. "
            )

    for domain in DOMAINS:
        result = comparisons["D_vs_C"]["domains"][domain]["dice"]
        conclusion += (f"On {domain}, the Model D minus C mean Dice difference "
                       f"was {result['absolute_difference']:+.4f}. ")
    conclusion += ("The comparison does not isolate the effect of pretraining "
                   "from architecture and capacity. ")
    conclusion += (
        "These are observed performance differences "
        "for fixed checkpoints and a single training seed. "
        "Independent laboratory validation and additional "
        "training repetitions remain necessary."
    )

    output = {
        "schema_version": 1,
        "evaluation_split": evaluation["split"],
        "test_records": evaluation["records"],
        "domain_counts": EXPECTED_COUNTS,
        "domains": DOMAINS,
        "model_order": list(models),
        "methods": methods,
        "training": {
            "B": training_b,
            "C": training_c,
            "D": training_d,
        },
        "comparisons": comparisons,
        "paired_statistics": paired,
        "uncertainty": uncertainty,
        "ranking": ranking,
        "conclusion": conclusion,
        "dinov2": {
            "included": True,
            "config": config_d,
        },
        "source_sha256": sources,
    }

    args.output.parent.mkdir(
        parents=True, exist_ok=True
    )

    temporary = args.output.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            output,
            indent=2,
            allow_nan=False,
        ) + "\n"
    )

    temporary.replace(args.output)

    print("\n===== DYNAMIC CONCLUSION =====")
    print(conclusion)

    print("\nBest macro Dice:", ranking["macro_dice"])
    print("Best macro IoU:", ranking["macro_iou"])

    print("\nReport data written to:", args.output)

    print("===== UNIFIED REPORT DATA GENERATED =====")


if __name__ == "__main__":
    main()
