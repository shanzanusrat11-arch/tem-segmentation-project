"""Safely extend completed 30-epoch runs to 100 epochs."""

import hashlib
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "experiments/multidomain_finetuning/runs"

OLD_EPOCHS = 30
NEW_EPOCHS = 100

EXPECTED = {
    "full": {
        "best_epoch": 26,
        "best_sha256":
            "b531ce350b760797bb30090d5cce395fd1913de5a221d0777ae60301c6cd6b7a",
    },
    "full_emps_control": {
        "best_epoch": 9,
        "best_sha256":
            "c1541b7c80cdc93f8f9d1a5da51d20566417522442e550b42934f59d9d1a8e82",
    },
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor)
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert torch.equal(a, b)

    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])

    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b)
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_equal(x, y)

    else:
        assert a == b


def main():

    prepared = []

    for name, expected in EXPECTED.items():

        run = RUNS / name
        archive = RUNS / (name + "_30epochs")

        path = run / "resume.pt"
        config_path = run / "config.json"

        assert sha256(path) == sha256(
            archive / "resume.pt"
        )

        assert sha256(config_path) == sha256(
            archive / "config.json"
        )

        assert sha256(run / "best_model.pt") == (
            expected["best_sha256"]
        )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        config = json.loads(config_path.read_text())

        assert checkpoint["schema_version"] == 1
        assert checkpoint["completed_epoch"] == OLD_EPOCHS
        assert len(checkpoint["history"]) == OLD_EPOCHS
        assert checkpoint["best_epoch"] == expected["best_epoch"]
        assert checkpoint["config"] == config
        assert config["epochs"] == OLD_EPOCHS

        assert config["training_script_sha256"] == sha256(
            ROOT / "src/train_multidomain.py"
        )

        assert config["resume_module_sha256"] == sha256(
            ROOT / "src/multidomain_resume.py"
        )

        assert [
            row["epoch"] for row in checkpoint["history"]
        ] == list(range(1, OLD_EPOCHS + 1))

        assert checkpoint["best_score"] == max(
            row["validation_macro_dice"]
            for row in checkpoint["history"]
        )

        assert checkpoint["optimizer_state_dict"]["state"]
        assert checkpoint["rng"]["cuda"]

        new_config = dict(config)
        new_config["epochs"] = NEW_EPOCHS

        migrated = dict(checkpoint)
        migrated["config"] = new_config

        prepared.append(
            (name, run, archive, checkpoint, migrated)
        )

        print(f"PASS: {name} pre-migration checks")

    for name, run, archive, original, migrated in prepared:

        temporary = run / "resume_extended.pt.part"

        torch.save(migrated, temporary)

        restored = torch.load(
            temporary,
            map_location="cpu",
            weights_only=True
        )

        assert_equal(restored, migrated)

        comparison = dict(restored)
        comparison["config"] = dict(restored["config"])
        comparison["config"]["epochs"] = OLD_EPOCHS

        assert_equal(comparison, original)

        temporary.replace(run / "resume.pt")

        config_temp = run / "config.json.part"

        config_temp.write_text(
            json.dumps(
                migrated["config"],
                indent=2,
                sort_keys=True
            ) + "\n"
        )

        config_temp.replace(run / "config.json")

        record = {
            "previous_epoch_limit": OLD_EPOCHS,
            "new_epoch_limit": NEW_EPOCHS,
            "completed_epochs": restored["completed_epoch"],
            "next_epoch": restored["completed_epoch"] + 1,
            "preserved_best_epoch": restored["best_epoch"],
            "preserved_best_score": restored["best_score"],
            "original_resume_sha256": sha256(
                archive / "resume.pt"
            ),
            "extended_resume_sha256": sha256(
                run / "resume.pt"
            ),
            "only_configuration_change": "epochs",
            "all_other_checkpoint_contents_verified": True
        }

        (run / "epoch_extension.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )

        print(f"\n===== {name} =====")
        print(json.dumps(record, indent=2))
        print("PASS: Checkpoint migration")

    print("\n===== ALL EPOCH EXTENSION CHECKS PASSED =====")


if __name__ == "__main__":
    main()
