"""Deterministic source-level multi-domain validation."""

import numpy as np
import torch

from multidomain_data import extract_patch


DOMAINS = ("EMPS", "HRTEM", "Co3O4")


def axis_positions(length, size=256):

    if length % size != 0:
        raise ValueError(
            f"Dimension {length} is not divisible by {size}"
        )

    return range(0, length, size)


def segmentation_metrics(tp, fp, fn):

    dice_denominator = 2 * tp + fp + fn
    iou_denominator = tp + fp + fn

    return {
        "dice": (
            2 * tp / dice_denominator
            if dice_denominator else 1.0
        ),
        "iou": (
            tp / iou_denominator
            if iou_denominator else 1.0
        ),
        "precision": (
            tp / (tp + fp)
            if tp + fp else None
        ),
        "recall": (
            tp / (tp + fn)
            if tp + fn else None
        )
    }


def select_validation_records(loader, pilot=False):

    selected = {}

    for domain in DOMAINS:

        records = sorted(
            [
                record
                for record in loader.by_id.values()
                if record["split"] == "validation"
                and record["source_dataset"] == domain
            ],
            key=lambda record: record["image_id"]
        )

        assert records, f"No validation records: {domain}"

        if pilot:

            count = {
                "EMPS": 12,
                "HRTEM": 3,
                "Co3O4": 12
            }[domain]

            indices = np.linspace(
                0, len(records) - 1,
                count, dtype=int
            )

            records = [
                records[i] for i in indices
            ]

        selected[domain] = records

    return selected


@torch.inference_mode()
def validate(
    model,
    loader,
    device,
    pilot=False,
    threshold=0.5,
    batch_size=12
):

    model.eval()

    selected = select_validation_records(
        loader, pilot=pilot
    )

    summaries = {}
    image_results = []

    for domain in DOMAINS:

        domain_results = []

        for record in selected[domain]:

            assert record["split"] == "validation"

            image_id = record["image_id"]

            image, mask = loader.load(image_id)

            assert image.shape == mask.shape

            height, width = image.shape

            coordinates = [
                (row, col)
                for row in axis_positions(height)
                for col in axis_positions(width)
            ]

            tp = fp = fn = tn = 0

            for start in range(
                0, len(coordinates), batch_size
            ):

                patches = [
                    extract_patch(image, mask, row, col)
                    for row, col in
                    coordinates[start:start + batch_size]
                ]

                x = torch.from_numpy(
                    np.stack([p[0] for p in patches])
                ).to(device)

                y = torch.from_numpy(
                    np.stack([p[1] for p in patches])
                ).to(device).bool()

                probabilities = torch.sigmoid(model(x))

                assert torch.isfinite(probabilities).all()

                prediction = probabilities >= threshold

                tp += int((prediction & y).sum().item())
                fp += int((prediction & ~y).sum().item())
                fn += int((~prediction & y).sum().item())
                tn += int((~prediction & ~y).sum().item())

            assert tp + fp + fn + tn == height * width

            result = {
                "image_id": image_id,
                "dataset": domain,
                "patches": len(coordinates),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "true_foreground": (
                    (tp + fn) / (height * width)
                ),
                "predicted_foreground": (
                    (tp + fp) / (height * width)
                ),
                **segmentation_metrics(tp, fp, fn)
            }

            domain_results.append(result)
            image_results.append(result)

        summaries[domain] = {
            "records": len(domain_results),
            "patches": sum(
                r["patches"] for r in domain_results
            ),
            "dice": float(np.mean([
                r["dice"] for r in domain_results
            ])),
            "iou": float(np.mean([
                r["iou"] for r in domain_results
            ])),
            "true_foreground": float(np.mean([
                r["true_foreground"]
                for r in domain_results
            ])),
            "predicted_foreground": float(np.mean([
                r["predicted_foreground"]
                for r in domain_results
            ]))
        }

        print(
            f"{domain}: "
            f"records={summaries[domain]['records']}, "
            f"Dice={summaries[domain]['dice']:.6f}, "
            f"IoU={summaries[domain]['iou']:.6f}",
            flush=True
        )

    return {
        "pilot": pilot,
        "threshold": threshold,
        "domains": summaries,
        "macro_dice": float(np.mean([
            summaries[d]["dice"] for d in DOMAINS
        ])),
        "macro_iou": float(np.mean([
            summaries[d]["iou"] for d in DOMAINS
        ])),
        "image_results": image_results
    }
