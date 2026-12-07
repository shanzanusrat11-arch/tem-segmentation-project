"""Validate balanced sampling and actual training tensors."""

import json
import time
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from multidomain_sampler import (
    MultiDomainPatchDataset,
    BalancedBatchSampler
)


ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/multidomain_finetuning"


def check_schedule(dataset, schedule):

    counts = Counter()
    unique = {}
    hrtem_positive = 0
    hrtem_empty = 0

    assert len(schedule) == 128

    for batch in schedule:

        assert len(batch) == 12

        batch_counts = Counter()
        positive = 0
        empty = 0

        for index, seed in batch:

            patch = dataset.patches[index]
            domain = patch["dataset"]

            assert patch["split"] == "train"

            counts[domain] += 1
            batch_counts[domain] += 1

            unique.setdefault(
                domain, set()
            ).add(index)

            if domain == "HRTEM":

                if patch["foreground_pixels"] > 0:
                    positive += 1
                else:
                    empty += 1

        assert dict(batch_counts) == {
            "EMPS": 4,
            "HRTEM": 4,
            "Co3O4": 4
        }

        assert positive == 2
        assert empty == 2

        hrtem_positive += positive
        hrtem_empty += empty

    assert dict(counts) == {
        "EMPS": 512,
        "HRTEM": 512,
        "Co3O4": 512
    }

    assert len(unique["EMPS"]) == 292
    assert len(unique["Co3O4"]) == 512
    assert len(unique["HRTEM"]) == 512

    assert hrtem_positive == 256
    assert hrtem_empty == 256

    return {
        "batches": len(schedule),
        "samples": sum(counts.values()),
        "domain_counts": dict(counts),
        "unique_counts": {
            k: len(v)
            for k, v in unique.items()
        },
        "hrtem_positive": hrtem_positive,
        "hrtem_empty": hrtem_empty
    }


def main():

    torch.set_num_threads(2)

    dataset = MultiDomainPatchDataset(
        cache_mib=256,
        augment=True
    )

    sampler = BalancedBatchSampler(dataset)

    print("===== SAMPLER SCHEDULE VALIDATION =====")

    sampler.set_epoch(0)
    epoch0 = list(sampler)

    stats0 = check_schedule(
        dataset, epoch0
    )

    print("Epoch 0:", stats0)

    sampler.set_epoch(0)

    assert list(sampler) == epoch0

    print("PASS: Same epoch is reproducible")

    sampler.set_epoch(1)
    epoch1 = list(sampler)

    stats1 = check_schedule(
        dataset, epoch1
    )

    print("Epoch 1:", stats1)

    assert epoch0 != epoch1

    print("PASS: Sampling changes across epochs")

    print("\n===== AUGMENTATION VALIDATION =====")

    key = epoch0[0][0]

    dataset.augment = False
    original = dataset[key]

    dataset.augment = True
    augmented = dataset[key]
    repeated = dataset[key]

    assert torch.equal(
        augmented["image"],
        repeated["image"]
    )

    assert torch.equal(
        augmented["mask"],
        repeated["mask"]
    )

    matched = False

    for k in range(4):

        for flip in [False, True]:

            x = torch.rot90(
                original["image"], k, (1, 2)
            )

            y = torch.rot90(
                original["mask"], k, (1, 2)
            )

            if flip:

                x = torch.flip(x, (2,))
                y = torch.flip(y, (2,))

            if (
                torch.equal(x, augmented["image"])
                and torch.equal(y, augmented["mask"])
            ):
                matched = True

    assert matched

    print("PASS: Deterministic augmentation")
    print("PASS: Image and mask transformed together")

    print("\n===== ACTUAL DATALOADER TEST =====")

    sampler.set_epoch(0)

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=0
    )

    start = time.perf_counter()
    checked = 0

    for batch in loader:

        x = batch["image"]
        y = batch["mask"]

        assert x.shape == (12, 1, 256, 256)
        assert y.shape == (12, 1, 256, 256)

        assert x.dtype == torch.float32
        assert y.dtype == torch.float32

        assert torch.isfinite(x).all()
        assert x.min() >= 0
        assert x.max() <= 1

        assert torch.all(
            (y == 0) | (y == 1)
        )

        assert torch.equal(
            y.sum(dim=(1, 2, 3)).long(),
            batch["foreground_pixels"]
        )

        assert dict(
            Counter(batch["dataset"])
        ) == {
            "EMPS": 4,
            "HRTEM": 4,
            "Co3O4": 4
        }

        checked += 1

        print(
            f"Batch {checked}: PASS",
            "shape:", tuple(x.shape),
            "foreground:", round(
                float(y.mean()), 5
            ),
            flush=True
        )

        if checked == 8:
            break

    elapsed = time.perf_counter() - start

    assert checked == 8

    assert (
        dataset.loader.cache_bytes
        <= dataset.loader.cache_limit
    )

    print("\n===== PERFORMANCE =====")
    print("Actual batches checked:", checked)
    print("Actual samples checked:", checked * 12)
    print("Elapsed seconds:", round(elapsed, 3))
    print("Seconds per batch:", round(
        elapsed / checked, 3
    ))
    print("Cache usage MiB:",
          dataset.loader.cache_bytes / 1024**2)

    report = {
        "schema_version": 1,
        "epoch_0": stats0,
        "epoch_1": stats1,
        "deterministic_sampling": True,
        "epoch_variation": True,
        "augmentation_alignment": True,
        "actual_batches_checked": checked,
        "actual_samples_checked": checked * 12,
        "elapsed_seconds": elapsed,
        "seconds_per_batch": elapsed / checked,
        "passed": True
    }

    output = EXP / "sampler_validation.json"

    temporary = output.with_suffix(".json.part")

    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True)
        + "\n"
    )

    temporary.replace(output)

    print("Saved:", output.relative_to(ROOT))

    print("\n===== ALL SAMPLER CHECKS PASSED =====")


if __name__ == "__main__":
    main()
