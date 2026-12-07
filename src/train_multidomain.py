"""Fine-tune the pretrained EMPS U-Net on three TEM domains."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_report import TinyUNet, combined_loss

from multidomain_sampler import (
    MultiDomainPatchDataset,
    BalancedBatchSampler
)

from multidomain_validation import validate

from multidomain_resume import (
    save_resume,
    load_resume,
    cpu_copy
)
from emps_control_sampler import EMPSControlBatchSampler


ROOT = Path(__file__).resolve().parent.parent

EXP = ROOT / "experiments/multidomain_finetuning"

CHECKPOINT = (
    ROOT / "experiments/gpu_100_epochs_checkpoint/"
    "artifacts/best_model.pt"
)

EXPECTED_SHA256 = (
    "9cc32a686193ac69a00effff8743f0e464"
    "39c1da57a5445db3386ea888dfb14d"
)

SEED = 42


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_json(path, content):

    temporary = path.with_suffix(".json.part")

    temporary.write_text(
        json.dumps(content, indent=2, sort_keys=True)
        + "\n"
    )

    temporary.replace(path)


def save_checkpoint(
    path, model, epoch, validation, mode
):

    temporary = path.with_suffix(".pt.part")

    torch.save(
        {
            "model_state_dict": {
                name: value.detach().cpu().clone()
                for name, value in
                model.state_dict().items()
            },
            "architecture": "TinyUNet",
            "initial_checkpoint_sha256":
                EXPECTED_SHA256,
            "initial_best_epoch": 97,
            "best_epoch": epoch,
            "prediction_threshold": 0.5,
            "validation_macro_dice":
                validation["macro_dice"],
            "validation_macro_iou":
                validation["macro_iou"],
            "seed": SEED,
            "mode": mode
        },
        temporary
    )

    temporary.replace(path)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=2
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0001
    )

    parser.add_argument(
        "--training-domain",
        choices=["multidomain", "emps-only"],
        default="multidomain"
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the last completed epoch"
    )

    args = parser.parse_args()

    assert args.epochs >= 1
    assert args.learning_rate > 0

    if args.device == "cuda":
        assert torch.cuda.is_available()

    if args.mode == "full":
        assert args.device == "cuda", (
            "Full training requires CUDA"
        )

    pilot = args.mode == "pilot"

    run_name = (
        args.mode
        if args.training_domain == "multidomain"
        else args.mode + "_emps_control"
    )

    output = EXP / "runs" / run_name

    resume_path = output / "resume.pt"

    if args.resume:

        if not resume_path.is_file():
            raise FileNotFoundError(
                f"No resume checkpoint: {resume_path}"
            )

    elif output.exists():

        raise FileExistsError(
            f"Run already exists: {output}. "
            "Use --resume for a resumable run."
        )

    assert sha256(CHECKPOINT) == EXPECTED_SHA256

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if args.device == "cuda":
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    torch.set_num_threads(2)

    device = torch.device(args.device)

    dataset = MultiDomainPatchDataset(
        cache_mib=256,
        augment=True
    )

    if args.training_domain == "emps-only":
        sampler = EMPSControlBatchSampler(dataset)
    else:
        sampler = BalancedBatchSampler(dataset)

    train_loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0
    )

    pretrained = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    assert pretrained["best_epoch"] == 97
    assert pretrained["prediction_threshold"] == 0.5

    model = TinyUNet()

    model.load_state_dict(
        pretrained["model_state_dict"],
        strict=True
    )

    initial_state = {
        name: value.detach().cpu().clone()
        for name, value in
        model.state_dict().items()
    }

    model = model.to(device)

    parameter_count = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameter_count == 29617

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate
    )

    output.mkdir(
        parents=True,
        exist_ok=args.resume
    )

    config = {
        "mode": args.mode,
        "training_domain": args.training_domain,
        "device": str(device),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "optimizer": "Adam",
        "loss": "BCE + soft Dice",
        "seed": SEED,
        "parameters": parameter_count,
        "batches_per_epoch": len(sampler),
        "prediction_threshold": 0.5,
        "checkpoint_selection": "validation_macro_dice",
        "initial_checkpoint_sha256": EXPECTED_SHA256,
        "torch_version": str(torch.__version__),
        "training_script_sha256": sha256(
            Path(__file__).resolve()
        ),
        "validation_script_sha256": sha256(
            ROOT / "src/multidomain_validation.py"
        ),
        "sampler_script_sha256": sha256(
            ROOT / "src/multidomain_sampler.py"
        ),
        "control_sampler_sha256": sha256(
            ROOT / "src/emps_control_sampler.py"
        ),
        "data_loader_sha256": sha256(
            ROOT / "src/multidomain_data.py"
        ),
        "resume_module_sha256": sha256(
            ROOT / "src/multidomain_resume.py"
        ),
        "manifest_sha256": sha256(
            EXP / "multidomain_manifest.json"
        ),
        "patch_index_sha256": sha256(
            EXP / "training_patch_index.json"
        ),
        "sampling_config_sha256": sha256(
            EXP / "sampling_config.json"
        ),
        "preprocessing_config_sha256": sha256(
            EXP / "preprocessing_config.json"
        )
    }

    print("===== MULTI-DOMAIN FINE-TUNING =====")
    print(json.dumps(config, indent=2))

    if args.resume:

        checkpoint = load_resume(
            resume_path,
            model,
            optimizer,
            config
        )

        baseline = json.loads(
            (output / "baseline_validation.json").read_text()
        )

        history = checkpoint["history"]
        best_epoch = checkpoint["best_epoch"]
        best_score = checkpoint["best_score"]
        best_state = checkpoint["best_state"]

        start_epoch = checkpoint["completed_epoch"] + 1

        # Reconstruct derived artifacts from the
        # authoritative resume checkpoint.

        save_json(output / "history.json", history)

        if history:

            last_validation = json.loads(
                (
                    output /
                    f"validation_epoch_{start_epoch - 1:03d}.json"
                ).read_text()
            )

            save_checkpoint(
                output / "last_model.pt",
                model,
                start_epoch - 1,
                last_validation,
                args.mode
            )

        if best_epoch > 0:

            current_state = cpu_copy(
                model.state_dict()
            )

            best_validation = json.loads(
                (
                    output /
                    f"validation_epoch_{best_epoch:03d}.json"
                ).read_text()
            )

            model.load_state_dict(best_state)

            save_checkpoint(
                output / "best_model.pt",
                model,
                best_epoch,
                best_validation,
                args.mode
            )

            model.load_state_dict(current_state)

        print(
            f"Resuming from epoch {start_epoch}",
            flush=True
        )

    else:

        save_json(output / "config.json", config)

        print("\\n===== PRETRAINED BASELINE VALIDATION =====")

        baseline = validate(
            model,
            dataset.loader,
            device,
            pilot=pilot
        )

        save_json(
            output / "baseline_validation.json",
            baseline
        )

        save_checkpoint(
            output / "baseline_model.pt",
            model,
            0,
            baseline,
            args.mode
        )

        history = []
        best_score = -1.0
        best_epoch = 0
        best_state = None
        start_epoch = 1

        save_resume(
            resume_path,
            model,
            optimizer,
            0,
            history,
            best_epoch,
            best_score,
            best_state,
            config
        )

    print(
        "Initial macro Dice:",
        f"{baseline['macro_dice']:.6f}",
        flush=True
    )

    for epoch in range(start_epoch, args.epochs + 1):

        start = time.perf_counter()

        sampler.set_epoch(epoch - 1)

        model.train()

        losses = []

        print(
            f"\n===== EPOCH {epoch}/{args.epochs} =====",
            flush=True
        )

        for step, batch in enumerate(
            train_loader, start=1
        ):

            x = batch["image"].to(device)
            y = batch["mask"].to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(x)

            loss = combined_loss(logits, y)

            assert torch.isfinite(loss)

            loss.backward()

            for parameter in model.parameters():

                if parameter.grad is not None:
                    assert torch.isfinite(
                        parameter.grad
                    ).all()

            optimizer.step()

            losses.append(float(loss.item()))

            if step % 16 == 0 or step == len(sampler):

                print(
                    f"Batch {step}/{len(sampler)}: "
                    f"mean loss={np.mean(losses):.6f}",
                    flush=True
                )

        assert len(losses) == len(sampler)

        training_seconds = time.perf_counter() - start

        print("\n===== VALIDATION =====")

        validation = validate(
            model, dataset.loader, device,
            pilot=pilot
        )

        score = validation["macro_dice"]

        changed = sum(
            not torch.equal(
                value.detach().cpu(),
                initial_state[name]
            )
            for name, value in
            model.state_dict().items()
        )

        assert changed > 0

        entry = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_macro_dice": score,
            "validation_macro_iou":
                validation["macro_iou"],
            "validation_domains":
                validation["domains"],
            "changed_parameter_tensors": changed,
            "training_seconds": training_seconds,
            "epoch_seconds":
                time.perf_counter() - start
        }

        history.append(entry)

        save_json(
            output / f"validation_epoch_{epoch:03d}.json",
            validation
        )

        if score > best_score:

            best_score = score
            best_epoch = epoch
            best_state = cpu_copy(
                model.state_dict()
            )

            save_checkpoint(
                output / "best_model.pt",
                model, epoch, validation, args.mode
            )

            print("New best checkpoint saved")

        save_checkpoint(
            output / "last_model.pt",
            model, epoch, validation, args.mode
        )

        save_resume(
            resume_path,
            model,
            optimizer,
            epoch,
            history,
            best_epoch,
            best_score,
            best_state,
            config
        )

        save_json(
            output / "history.json",
            history
        )

        print(
            f"Epoch {epoch}: "
            f"loss={entry['train_loss']:.6f}, "
            f"macro Dice={score:.6f}, "
            f"changed tensors={changed}, "
            f"seconds={entry['epoch_seconds']:.2f}",
            flush=True
        )

    assert sha256(CHECKPOINT) == EXPECTED_SHA256

    summary = {
        "completed_epochs": len(history),
        "training_domain": args.training_domain,
        "baseline_outperformed": (
            best_score > baseline["macro_dice"]
        ),
        "best_epoch": best_epoch,
        "baseline_macro_dice":
            baseline["macro_dice"],
        "best_macro_dice": best_score,
        "macro_dice_improvement":
            best_score - baseline["macro_dice"],
        "best_checkpoint_sha256": sha256(
            output / "best_model.pt"
        ),
        "original_checkpoint_unchanged": True,
        "test_evaluation_performed": False
    }

    save_json(output / "summary.json", summary)

    print("\n===== FINE-TUNING SUMMARY =====")
    print(json.dumps(summary, indent=2))

    print("\n===== FINE-TUNING COMPLETE =====")


if __name__ == "__main__":
    main()
