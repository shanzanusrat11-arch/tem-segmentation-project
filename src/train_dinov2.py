"""Train a frozen DINOv2 encoder with a TEM segmentation decoder."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dinov2_model import DINOv2Segmentation, WEIGHTS
from multidomain_sampler import (
    MultiDomainPatchDataset,
    BalancedBatchSampler,
)
from multidomain_validation import validate
from train_report import combined_loss

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/dinov2_segmentation"
DATA_EXP = ROOT / "experiments/multidomain_finetuning"

SEED = 42


def sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def save_json(path, value):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            value, indent=2, allow_nan=False
        ) + "\n"
    )

    temporary.replace(path)


def save_checkpoint(path, value):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(value, temporary)
    temporary.replace(path)


def decoder_state(model):

    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if not name.startswith("encoder.")
    }


def verify_protected_checkpoints():

    path = EXP / "provenance/protected_checkpoints.sha256"

    for line in path.read_text().splitlines():

        expected, filename = line.split(maxsplit=1)

        assert sha256(ROOT / filename.strip()) == expected

    print("Protected U-Net checkpoints unchanged", flush=True)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs", type=int, default=100
    )

    parser.add_argument(
        "--learning-rate", type=float, default=1e-4
    )

    parser.add_argument(
        "--max-hours", type=float, default=8.0
    )

    args = parser.parse_args()

    assert args.epochs >= 1
    assert args.max_hours > 0
    assert args.learning_rate > 0

    job_start = time.perf_counter()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    assert torch.cuda.is_available()

    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda")

    verify_protected_checkpoints()

    output = EXP / "runs/full"

    output.mkdir(
        parents=True, exist_ok=False
    )

    print("===== DINOV2 FULL TRAINING =====")
    print("GPU:", torch.cuda.get_device_name(0))

    model = DINOv2Segmentation().to(device)

    counts = model.parameter_counts()

    assert counts["total"] == 22596449
    assert counts["trainable"] == 539873

    encoder_before = {
        name: value.detach().cpu().clone()
        for name, value in model.encoder.state_dict().items()
    }

    initial_decoder = decoder_state(model)

    optimizer = torch.optim.Adam(
        [
            p for p in model.parameters()
            if p.requires_grad
        ],
        lr=args.learning_rate,
    )

    dataset = MultiDomainPatchDataset(
        cache_mib=256,
        augment=True,
    )

    sampler = BalancedBatchSampler(dataset)

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0,
    )

    assert len(sampler) == 128

    config = {
        "architecture": "DINOv2 ViT-S/14 + CNN decoder",
        "encoder_frozen": True,
        "training_domain": "multidomain",
        "epochs": args.epochs,
        "max_hours": args.max_hours,
        "learning_rate": args.learning_rate,
        "optimizer": "Adam",
        "loss": "BCE + soft Dice",
        "seed": SEED,
        "batch_size": 12,
        "batches_per_epoch": len(sampler),
        "patch_size": 256,
        "encoder_input_size": 266,
        "prediction_threshold": 0.5,
        "checkpoint_selection": "validation_macro_dice",
        "parameter_counts": counts,
        "pretrained_weights_sha256": sha256(WEIGHTS),
        "dinov2_commit": (
            EXP / "provenance/dinov2_commit.txt"
        ).read_text().strip(),
        "torch_version": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "source_sha256": {
            name: sha256(ROOT / "src" / name)
            for name in [
                "train_dinov2.py",
                "dinov2_model.py",
                "multidomain_sampler.py",
                "multidomain_validation.py",
                "multidomain_data.py",
                "train_report.py",
            ]
        },
        "data_sha256": {
            name: sha256(DATA_EXP / name)
            for name in [
                "multidomain_manifest.json",
                "training_patch_index.json",
                "sampling_config.json",
                "preprocessing_config.json",
            ]
        },
    }

    save_json(output / "config.json", config)

    print(json.dumps(config, indent=2), flush=True)

    print("\n===== INITIAL VALIDATION =====")

    baseline = validate(
        model, dataset.loader, device,
        pilot=False,
        threshold=0.5,
        batch_size=12,
    )

    save_json(
        output / "baseline_validation.json",
        baseline,
    )

    history = []
    best_score = -1.0
    best_epoch = 0
    stop_reason = "requested_epochs_completed"

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(1, args.epochs + 1):

        start = time.perf_counter()

        sampler.set_epoch(epoch - 1)

        model.train()

        assert not model.encoder.training

        losses = []

        print(
            f"\n===== EPOCH {epoch}/{args.epochs} =====",
            flush=True,
        )

        for step, batch in enumerate(loader, start=1):

            x = batch["image"].to(device)
            y = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)

            loss = combined_loss(logits, y)

            assert torch.isfinite(loss)

            loss.backward()

            for name, p in model.named_parameters():

                if p.requires_grad:
                    assert p.grad is not None, name
                    assert torch.isfinite(p.grad).all(), name
                else:
                    assert p.grad is None, name

            optimizer.step()

            losses.append(float(loss.item()))

            if step % 32 == 0:

                print(
                    f"Batch {step}/{len(sampler)}: "
                    f"loss={np.mean(losses):.6f}",
                    flush=True,
                )

        assert len(losses) == len(sampler)

        torch.cuda.synchronize()

        training_seconds = time.perf_counter() - start

        print("\n===== FULL VALIDATION =====")

        validation = validate(
            model, dataset.loader, device,
            pilot=False,
            threshold=0.5,
            batch_size=12,
        )

        assert sum(
            d["records"]
            for d in validation["domains"].values()
        ) == 206

        assert sum(
            d["patches"]
            for d in validation["domains"].values()
        ) == 17738

        score = validation["macro_dice"]

        for name, value in model.encoder.state_dict().items():

            assert torch.equal(
                value.detach().cpu(),
                encoder_before[name],
            ), name

        current_decoder = decoder_state(model)

        changed = sum(
            not torch.equal(value, initial_decoder[name])
            for name, value in current_decoder.items()
        )

        assert changed > 0

        entry = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_macro_dice": score,
            "validation_macro_iou": validation["macro_iou"],
            "validation_domains": validation["domains"],
            "changed_parameter_tensors": changed,
            "encoder_unchanged": True,
            "training_seconds": training_seconds,
            "epoch_seconds": time.perf_counter() - start,
        }

        history.append(entry)

        save_json(
            output / f"validation_epoch_{epoch:03d}.json",
            validation,
        )

        checkpoint = {
            "architecture": "DINOv2Segmentation",
            "decoder_state_dict": current_decoder,
            "pretrained_weights_sha256": config[
                "pretrained_weights_sha256"
            ],
            "epoch": epoch,
            "prediction_threshold": 0.5,
            "validation_macro_dice": score,
            "validation_macro_iou": validation["macro_iou"],
            "seed": SEED,
        }

        if score > best_score:

            best_score = score
            best_epoch = epoch

            save_checkpoint(
                output / "best_model.pt",
                {
                    **checkpoint,
                    "best_epoch": best_epoch,
                },
            )

            print("New best checkpoint saved")

        save_checkpoint(
            output / "last_model.pt",
            checkpoint,
        )

        save_json(output / "history.json", history)

        elapsed = time.perf_counter() - job_start

        print(
            f"Epoch {epoch}: "
            f"loss={entry['train_loss']:.6f}, "
            f"macro Dice={score:.6f}, "
            f"macro IoU={validation['macro_iou']:.6f}, "
            f"seconds={entry['epoch_seconds']:.2f}, "
            f"elapsed hours={elapsed / 3600:.3f}",
            flush=True,
        )

        # Leave time to complete the next epoch safely.
        remaining = args.max_hours * 3600 - elapsed

        if (
            epoch < args.epochs
            and remaining < 1.5 * max(
                e["epoch_seconds"] for e in history[-3:]
            ) + 60
        ):

            stop_reason = "time_budget_reached"
            break

    verify_protected_checkpoints()

    summary = {
        "architecture": config["architecture"],
        "completed_epochs": len(history),
        "requested_epochs": args.epochs,
        "stop_reason": stop_reason,
        "best_epoch": best_epoch,
        "baseline_macro_dice": baseline["macro_dice"],
        "best_macro_dice": best_score,
        "best_macro_iou": history[
            best_epoch - 1
        ]["validation_macro_iou"],
        "optimization_updates": len(history) * len(sampler),
        "patch_exposures": len(history) * len(sampler) * 12,
        "best_checkpoint_sha256": sha256(
            output / "best_model.pt"
        ),
        "pretrained_weights_sha256": sha256(WEIGHTS),
        "encoder_unchanged": True,
        "original_checkpoints_unchanged": True,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated() / 1024**3
        ),
        "elapsed_seconds": time.perf_counter() - job_start,
        "test_evaluation_performed": False,
    }

    save_json(output / "summary.json", summary)

    print("\n===== DINOV2 TRAINING SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("\n===== DINOV2 TRAINING COMPLETE =====")


if __name__ == "__main__":
    main()
