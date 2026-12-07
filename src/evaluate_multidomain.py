"""Frozen, paired evaluation of three TEM segmentation models."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from PIL import Image
from skimage.filters import threshold_otsu

from train_report import TinyUNet
from multidomain_data import MultiDomainSourceLoader
from multidomain_validation import segmentation_metrics

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/multidomain_finetuning"

DOMAINS = ("EMPS", "HRTEM", "Co3O4")
COUNTS = {"EMPS": 99, "HRTEM": 62, "Co3O4": 64}

SIZE = 256
STRIDE = 128
THRESHOLD = 0.5
BATCH_SIZE = 12

WEIGHT = np.maximum(
    np.outer(np.hanning(SIZE), np.hanning(SIZE)),
    0.001
).astype(np.float32)

CHECKPOINTS = {
    "A": (
        ROOT / "experiments/gpu_100_epochs_checkpoint/artifacts/best_model.pt",
        "9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d",
        97
    ),
    "B": (
        EXP / "runs/full_emps_control/best_model.pt",
        "c1541b7c80cdc93f8f9d1a5da51d20566417522442e550b42934f59d9d1a8e82",
        9
    ),
    "C": (
        EXP / "runs/full/best_model.pt",
        "2669ec9e01de19b5261800e9c707f6416c08982be85efdad069973e3bcd24031",
        99
    )
}

METHODS = ("A", "B", "C", "background", "otsu", "identity")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".json.part")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def axis_positions(length):
    assert length >= SIZE
    positions = list(range(0, length - SIZE + 1, STRIDE))

    if positions[-1] != length - SIZE:
        positions.append(length - SIZE)

    return positions


@torch.inference_mode()
def predict(model, image, device):

    height, width = image.shape

    coordinates = [
        (row, col)
        for row in axis_positions(height)
        for col in axis_positions(width)
    ]

    probability_sum = np.zeros(
        image.shape, dtype=np.float32
    )

    weight_sum = np.zeros(
        image.shape, dtype=np.float32
    )

    for start in range(0, len(coordinates), BATCH_SIZE):

        batch_coords = coordinates[start:start+BATCH_SIZE]

        patches = np.stack([
            image[row:row+SIZE, col:col+SIZE]
            for row, col in batch_coords
        ])

        x = torch.from_numpy(
            patches.astype(np.float32)[:, None] / 255.0
        ).to(device)

        probabilities = torch.sigmoid(
            model(x)
        ).cpu().numpy()[:, 0]

        assert np.isfinite(probabilities).all()

        for (row, col), probability in zip(
            batch_coords, probabilities
        ):
            region = np.s_[row:row+SIZE, col:col+SIZE]

            probability_sum[region] += probability * WEIGHT
            weight_sum[region] += WEIGHT

    assert weight_sum.min() > 0

    probability_sum /= weight_sum

    assert np.isfinite(probability_sum).all()

    return probability_sum >= THRESHOLD, len(coordinates)


def measure(prediction, mask):

    p = prediction.astype(bool, copy=False)
    t = mask.astype(bool, copy=False)

    assert p.shape == t.shape

    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    tn = int(np.count_nonzero(~p & ~t))

    assert tp + fp + fn + tn == t.size

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "true_foreground": (tp + fn) / t.size,
        "predicted_foreground": (tp + fp) / t.size,
        **segmentation_metrics(tp, fp, fn)
    }


def load_models(device):

    models = {}

    for name, (path, expected, epoch) in CHECKPOINTS.items():

        assert sha256(path) == expected, name

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        assert checkpoint["best_epoch"] == epoch
        assert checkpoint["prediction_threshold"] == THRESHOLD

        model = TinyUNet()

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        assert sum(p.numel() for p in model.parameters()) == 29617

        model.requires_grad_(False)
        model.to(device)
        model.eval()

        models[name] = model

        print(
            f"Model {name}: checkpoint verified, epoch {epoch}",
            flush=True
        )

    return models


def self_test(device):

    class ConstantModel(torch.nn.Module):
        def forward(self, x):
            return torch.ones_like(x) * 2.0

    model = ConstantModel().to(device).eval()

    for shape, expected_patches in [
        ((256, 256), 1),
        ((512, 512), 9),
        ((300, 450), 6)
    ]:

        image = np.zeros(shape, dtype=np.uint8)

        prediction, patches = predict(model, image, device)

        assert prediction.shape == shape
        assert prediction.all()
        assert patches == expected_patches

    truth = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    prediction = np.array([[1, 0], [1, 0]], dtype=np.uint8)

    result = measure(prediction, truth)

    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 1
    assert result["dice"] == 0.5
    assert abs(result["iou"] - 1/3) < 1e-12

    assert measure(truth, truth)["dice"] == 1.0
    assert measure(np.zeros_like(truth), truth)["dice"] == 0.0

    print("===== SYNTHETIC EVALUATION TESTS PASSED =====", flush=True)


def summarize(results):

    summaries = {}

    for method in METHODS:

        domains = {}

        for domain in DOMAINS:

            rows = [
                r for r in results
                if r["method"] == method
                and r["dataset"] == domain
            ]

            assert rows

            summary = {
                "records": len(rows),
                "groups": len({r["group_id"] for r in rows}),
                "patches": sum(r["patches"] for r in rows)
            }

            for metric in (
                "dice", "iou", "precision", "recall",
                "true_foreground", "predicted_foreground"
            ):

                values = [
                    r[metric] for r in rows
                    if r[metric] is not None
                ]

                summary[metric] = (
                    float(np.mean(values)) if values else None
                )

                summary[metric + "_valid_records"] = len(values)

            for key in ("tp", "fp", "fn", "tn"):
                summary[key] = sum(r[key] for r in rows)

            domains[domain] = summary

        summaries[method] = {
            "domains": domains,
            "macro_dice": float(np.mean([
                domains[d]["dice"] for d in DOMAINS
            ])),
            "macro_iou": float(np.mean([
                domains[d]["iou"] for d in DOMAINS
            ]))
        }

    return summaries


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode", choices=["pilot", "full"], required=True
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    self_test(device)

    manifest_path = EXP / "multidomain_manifest.json"

    assert sha256(manifest_path) == (
        "d8f0fdd36023331c56854675d92567ca675a5107dedb094a0e355c46623e2323"
    )

    config_path = EXP / "preprocessing_config.json"

    config = json.loads(config_path.read_text())

    assert config["patch_size"] == SIZE
    assert config["evaluation"]["patch_stride"] == STRIDE
    assert config["evaluation"]["stitching"] == "weighted_hann"
    assert config["evaluation"]["minimum_stitching_weight"] == 0.001
    assert config["evaluation"]["augmentation"] is False

    loader = MultiDomainSourceLoader(cache_mib=256)

    # Pilot uses validation records, not test records.
    split = "validation" if args.mode == "pilot" else "test"

    selected = []
    example_ids = set()

    for domain in DOMAINS:

        records = sorted([
            r for r in loader.records
            if r["split"] == split
            and r["source_dataset"] == domain
        ], key=lambda r: r["image_id"])

        if args.mode == "pilot":
            records = records[:1]
        else:
            assert len(records) == COUNTS[domain]

        selected.extend(records)

        # Fixed example selection before examining predictions.
        indices = np.linspace(
            0, len(records)-1,
            min(3, len(records)), dtype=int
        )

        example_ids.update(
            records[i]["image_id"] for i in indices
        )

    assert len(selected) == (
        3 if args.mode == "pilot" else 225
    )

    models = load_models(device)

    output = EXP / "evaluation" / args.mode

    output.mkdir(parents=True, exist_ok=False)

    examples = output / "examples"
    examples.mkdir()

    provenance = {
        "mode": args.mode,
        "split": split,
        "frozen_weights": True,
        "fine_tuning": False,
        "patch_size": SIZE,
        "stride": STRIDE,
        "threshold": THRESHOLD,
        "batch_size": BATCH_SIZE,
        "stitching": "weighted_hann",
        "minimum_weight": 0.001,
        "manifest_sha256": sha256(manifest_path),
        "preprocessing_sha256": sha256(config_path),
        "evaluation_script_sha256": sha256(Path(__file__)),
        "data_loader_sha256": sha256(ROOT / "src/multidomain_data.py"),
        "model_source_sha256": sha256(ROOT / "src/train_report.py"),
        "metric_source_sha256": sha256(ROOT / "src/multidomain_validation.py"),
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "checkpoint_sha256": {
            name: info[1]
            for name, info in CHECKPOINTS.items()
        },
        "selected_image_ids": [
            r["image_id"] for r in selected
        ],
        "example_image_ids": sorted(example_ids),
        "otsu_polarity": "bright_foreground",
        "identity_control": "ground_truth_sanity_check"
    }

    save_json(output / "provenance.json", provenance)

    results = []
    started = time.perf_counter()

    for index, record in enumerate(selected, 1):

        image_id = record["image_id"]
        domain = record["source_dataset"]

        image, mask = loader.load(image_id)

        assert record["split"] == split
        assert image.shape == mask.shape

        save_example = image_id in example_ids

        if save_example:

            example_dir = examples / f"{domain}_{index:03d}"
            example_dir.mkdir()

            Image.fromarray(image).save(
                example_dir / "image.png"
            )

            Image.fromarray(mask * 255).save(
                example_dir / "ground_truth.png"
            )

            save_json(example_dir / "record.json", record)

        for method in METHODS:

            begin = time.perf_counter()

            if method in models:

                prediction, patches = predict(
                    models[method], image, device
                )

            elif method == "background":

                prediction = np.zeros(
                    image.shape, dtype=bool
                )
                patches = 0

            elif method == "otsu":

                prediction = (
                    image > threshold_otsu(image)
                    if image.min() != image.max()
                    else np.zeros(image.shape, dtype=bool)
                )
                patches = 0

            else:

                prediction = mask.astype(bool)
                patches = 0

            elapsed = time.perf_counter() - begin

            result = {
                "method": method,
                "image_id": image_id,
                "dataset": domain,
                "group_id": record["group_id"],
                "material": record.get("material"),
                "split": split,
                "height": image.shape[0],
                "width": image.shape[1],
                "patches": patches,
                "inference_seconds": elapsed,
                **measure(prediction, mask)
            }

            if method == "identity":
                assert result["dice"] == 1.0
                assert result["iou"] == 1.0

            results.append(result)

            if save_example:

                Image.fromarray(
                    prediction.astype(np.uint8) * 255
                ).save(example_dir / f"{method}.png")

        save_json(output / "partial_results.json", results)

        print(
            f"Completed {index}/{len(selected)}: {domain}",
            flush=True
        )

    assert len(results) == len(selected) * len(METHODS)

    assert len({
        (r["method"], r["image_id"])
        for r in results
    }) == len(results)

    for name, (path, expected, epoch) in CHECKPOINTS.items():
        assert sha256(path) == expected

    if args.mode == "full":

        for method in ("A", "B", "C"):

            rows = [
                r for r in results if r["method"] == method
            ]

            assert Counter(
                r["dataset"] for r in rows
            ) == COUNTS

            assert sum(r["patches"] for r in rows) == 60257

    summaries = summarize(results)

    save_json(output / "image_results.json", results)

    save_json(output / "summary.json", {
        "mode": args.mode,
        "split": split,
        "records": len(selected),
        "total_method_record_evaluations": len(results),
        "checkpoints_unchanged": True,
        "elapsed_seconds": time.perf_counter() - started,
        "methods": summaries
    })

    for method, summary in summaries.items():

        print(
            f"{method}: "
            f"macro Dice={summary['macro_dice']:.6f}, "
            f"macro IoU={summary['macro_iou']:.6f}",
            flush=True
        )

    print("===== EVALUATION COMPLETED SUCCESSFULLY =====")


if __name__ == "__main__":
    main()
