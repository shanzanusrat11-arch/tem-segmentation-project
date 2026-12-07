"""Frozen held-out evaluation of DINOv2 TEM segmentation."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import evaluate_multidomain as shared

from dinov2_model import DINOv2Segmentation, WEIGHTS
from multidomain_data import MultiDomainSourceLoader


ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/dinov2_segmentation"
RUN = EXP / "runs/full"
DATA_EXP = ROOT / "experiments/multidomain_finetuning"

DOMAINS = shared.DOMAINS
COUNTS = shared.COUNTS


def verify_protected_checkpoints():

    for name, (path, expected, epoch) in shared.CHECKPOINTS.items():

        assert shared.sha256(path) == expected, name

    print("Original A/B/C checkpoints verified", flush=True)


def load_model(device):

    summary = json.loads(
        (RUN / "summary.json").read_text()
    )

    path = RUN / "best_model.pt"

    checkpoint_hash = shared.sha256(path)

    assert checkpoint_hash == summary["best_checkpoint_sha256"]

    weights_hash = shared.sha256(WEIGHTS)

    assert weights_hash == summary["pretrained_weights_sha256"]

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["architecture"] == "DINOv2Segmentation"

    assert checkpoint["best_epoch"] == summary["best_epoch"]

    assert checkpoint["prediction_threshold"] == shared.THRESHOLD

    assert checkpoint["pretrained_weights_sha256"] == weights_hash

    model = DINOv2Segmentation()

    state = checkpoint["decoder_state_dict"]

    expected_keys = {
        key for key in model.state_dict()
        if not key.startswith("encoder.")
    }

    assert set(state) == expected_keys

    encoder_before = {
        key: value.clone()
        for key, value in model.encoder.state_dict().items()
    }

    result = model.load_state_dict(
        state,
        strict=False
    )

    assert not result.unexpected_keys

    assert set(result.missing_keys) == {
        key for key in model.state_dict()
        if key.startswith("encoder.")
    }

    for key, value in model.encoder.state_dict().items():

        assert torch.equal(value, encoder_before[key])

    model.requires_grad_(False)
    model.to(device)
    model.eval()

    assert not model.training
    assert not model.encoder.training

    assert all(
        not p.requires_grad
        for p in model.parameters()
    )

    assert sum(
        p.numel() for p in model.parameters()
    ) == 22596449

    print(
        f"Model D verified: best epoch {summary['best_epoch']}",
        flush=True
    )

    return model, summary, checkpoint_hash, weights_hash


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        required=True
    )

    args = parser.parse_args()

    assert torch.cuda.is_available()

    device = torch.device("cuda")

    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    verify_protected_checkpoints()

    shared.self_test(device)

    manifest = DATA_EXP / "multidomain_manifest.json"

    config_path = DATA_EXP / "preprocessing_config.json"

    assert shared.sha256(manifest) == (
        "d8f0fdd36023331c56854675d92567ca675a5107dedb094a0e355c46623e2323"
    )

    assert shared.sha256(config_path) == (
        "3e0f8576493392069223cb17fad52b023520cba65b073e7247b54b7c3fd8b0d7"
    )

    config = json.loads(config_path.read_text())

    assert config["patch_size"] == shared.SIZE

    assert config["evaluation"]["patch_stride"] == shared.STRIDE

    assert config["evaluation"]["stitching"] == "weighted_hann"

    assert config["evaluation"]["minimum_stitching_weight"] == 0.001

    assert config["evaluation"]["augmentation"] is False

    model, training, checkpoint_hash, weights_hash = load_model(device)

    loader = MultiDomainSourceLoader(cache_mib=256)

    split = "validation" if args.mode == "pilot" else "test"

    selected = []
    example_ids = set()

    for domain in DOMAINS:

        records = sorted(
            [
                r for r in loader.records
                if r["split"] == split
                and r["source_dataset"] == domain
            ],
            key=lambda r: r["image_id"]
        )

        if args.mode == "pilot":

            records = records[:1]

        else:

            assert len(records) == COUNTS[domain]

        selected.extend(records)

        indices = np.linspace(
            0,
            len(records) - 1,
            min(3, len(records)),
            dtype=int
        )

        example_ids.update(
            records[i]["image_id"]
            for i in indices
        )

    assert len(selected) == (
        3 if args.mode == "pilot" else 225
    )

    reference_path = (
        DATA_EXP / "evaluation/full/image_results.json"
    )

    reference_hash = shared.sha256(reference_path)

    reference = json.loads(reference_path.read_text())

    reference_rows = {
        r["image_id"]: r
        for r in reference
        if r["method"] == "A"
    }

    assert len(reference_rows) == 225

    if args.mode == "full":

        assert {
            r["image_id"] for r in selected
        } == set(reference_rows)

        reference_provenance = json.loads(
            (
                DATA_EXP / "evaluation/full/provenance.json"
            ).read_text()
        )

        assert example_ids == set(
            reference_provenance["example_image_ids"]
        )

        print(
            "Identical A/B/C test population verified",
            flush=True
        )

    output = EXP / "evaluation" / args.mode

    output.mkdir(parents=True, exist_ok=False)

    examples = output / "examples"
    examples.mkdir()

    provenance = {
        "mode": args.mode,
        "split": split,
        "architecture": "DINOv2 ViT-S/14 + CNN decoder",
        "frozen_weights": True,
        "fine_tuning": False,
        "best_epoch": training["best_epoch"],
        "completed_training_epochs": training["completed_epochs"],
        "patch_size": shared.SIZE,
        "stride": shared.STRIDE,
        "threshold": shared.THRESHOLD,
        "batch_size": shared.BATCH_SIZE,
        "stitching": "weighted_hann",
        "minimum_weight": 0.001,
        "checkpoint_sha256": {"D": checkpoint_hash},
        "pretrained_weights_sha256": weights_hash,
        "manifest_sha256": shared.sha256(manifest),
        "preprocessing_sha256": shared.sha256(config_path),
        "evaluation_script_sha256": shared.sha256(Path(__file__)),
        "shared_evaluator_sha256": shared.sha256(
            ROOT / "src/evaluate_multidomain.py"
        ),
        "data_loader_sha256": shared.sha256(
            ROOT / "src/multidomain_data.py"
        ),
        "model_source_sha256": shared.sha256(
            ROOT / "src/dinov2_model.py"
        ),
        "metric_source_sha256": shared.sha256(
            ROOT / "src/multidomain_validation.py"
        ),
        "reference_results_sha256": reference_hash,
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "selected_image_ids": [
            r["image_id"] for r in selected
        ],
        "example_image_ids": sorted(example_ids)
    }

    shared.save_json(
        output / "provenance.json",
        provenance
    )

    results = []

    started = time.perf_counter()

    for index, record in enumerate(selected, 1):

        image_id = record["image_id"]

        domain = record["source_dataset"]

        image, mask = loader.load(image_id)

        assert record["split"] == split
        assert image.shape == mask.shape

        begin = time.perf_counter()

        prediction, patches = shared.predict(
            model,
            image,
            device
        )

        elapsed = time.perf_counter() - begin

        result = {
            "method": "D",
            "image_id": image_id,
            "dataset": domain,
            "group_id": record["group_id"],
            "material": record.get("material"),
            "split": split,
            "height": image.shape[0],
            "width": image.shape[1],
            "patches": patches,
            "inference_seconds": elapsed,
            **shared.measure(prediction, mask)
        }

        if args.mode == "full":

            original = reference_rows[image_id]

            for key in (
                "dataset",
                "group_id",
                "height",
                "width",
                "patches",
                "true_foreground"
            ):

                assert result[key] == original[key], (
                    image_id, key
                )

            assert (
                result["tp"] + result["fn"]
                ==
                original["tp"] + original["fn"]
            )

        results.append(result)

        if image_id in example_ids:

            directory = examples / f"{domain}_{index:03d}"

            directory.mkdir()

            Image.fromarray(image).save(
                directory / "image.png"
            )

            Image.fromarray(mask * 255).save(
                directory / "ground_truth.png"
            )

            Image.fromarray(
                prediction.astype(np.uint8) * 255
            ).save(directory / "D.png")

            shared.save_json(
                directory / "record.json",
                record
            )

        shared.save_json(
            output / "partial_results.json",
            results
        )

        print(
            f"Completed {index}/{len(selected)}: "
            f"{domain}, Dice={result['dice']:.6f}",
            flush=True
        )

    assert len(results) == len(selected)

    assert len({
        r["image_id"] for r in results
    }) == len(results)

    if args.mode == "full":

        assert Counter(
            r["dataset"] for r in results
        ) == COUNTS

        assert sum(
            r["patches"] for r in results
        ) == 60257

    verify_protected_checkpoints()

    assert shared.sha256(RUN / "best_model.pt") == checkpoint_hash

    assert shared.sha256(WEIGHTS) == weights_hash

    assert shared.sha256(reference_path) == reference_hash

    # Reuse the original aggregation implementation.
    # Restrict its method list temporarily to Model D.
    original_methods = shared.METHODS

    try:

        shared.METHODS = ("D",)

        summaries = shared.summarize(results)

    finally:

        shared.METHODS = original_methods

    shared.save_json(
        output / "image_results.json",
        results
    )

    shared.save_json(
        output / "summary.json",
        {
            "mode": args.mode,
            "split": split,
            "records": len(selected),
            "total_method_record_evaluations": len(results),
            "checkpoints_unchanged": True,
            "elapsed_seconds": time.perf_counter() - started,
            "methods": summaries
        }
    )

    for domain, values in summaries["D"]["domains"].items():

        print(
            f"{domain}: Dice={values['dice']:.6f}, "
            f"IoU={values['iou']:.6f}",
            flush=True
        )

    print(
        f"D: macro Dice={summaries['D']['macro_dice']:.6f}, "
        f"macro IoU={summaries['D']['macro_iou']:.6f}",
        flush=True
    )

    print("===== DINOV2 EVALUATION COMPLETED SUCCESSFULLY =====")


if __name__ == "__main__":
    main()
