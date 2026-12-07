"""Audit source-record integrity and exact duplicate risks."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from multidomain_data import MultiDomainSourceLoader


ROOT = Path(__file__).resolve().parent.parent

OUT = (
    ROOT / "experiments/multidomain_finetuning"
    / "data_audit.json"
)


def fingerprint(array):
    array = np.ascontiguousarray(array)

    h = hashlib.sha256()
    h.update(str(array.shape).encode())
    h.update(str(array.dtype).encode())
    h.update(array.tobytes())

    return h.hexdigest()


def verify_emps(record, image, mask):

    with Image.open(
        ROOT / record["image_path"]
    ) as raw:

        expected_image = np.asarray(
            raw.convert("L").resize(
                (256, 256),
                Image.Resampling.BILINEAR
            ),
            dtype=np.uint8
        )

    with Image.open(
        ROOT / record["label_path"]
    ) as raw:

        raw_mask = np.asarray(raw)

    expected_mask = np.asarray(
        Image.fromarray(
            (raw_mask > 0).astype(np.uint8)
        ).resize(
            (256, 256),
            Image.Resampling.NEAREST
        ),
        dtype=np.uint8
    )

    assert np.array_equal(image, expected_image), (
        "EMPS image mismatch",
        record["image_id"]
    )

    assert np.array_equal(mask, expected_mask), (
        "EMPS mask mismatch",
        record["image_id"]
    )


def main():

    loader = MultiDomainSourceLoader(
        cache_mib=64
    )

    hashes = defaultdict(list)
    counts = Counter()
    foreground = defaultdict(list)

    hrtem_patch_counts = Counter()

    emps_verified = 0

    print("===== MULTI-DOMAIN DATA AUDIT =====")
    print("Total records:", len(loader.records))

    for index, record in enumerate(
        loader.records, start=1
    ):

        dataset = record["source_dataset"]
        split = record["split"]
        image_id = record["image_id"]

        image, mask = loader.load(image_id)

        if dataset == "EMPS":

            verify_emps(record, image, mask)
            emps_verified += 1

        digest = fingerprint(image)

        hashes[digest].append({
            "image_id": image_id,
            "dataset": dataset,
            "split": split,
            "group_id": record["group_id"]
        })

        counts[dataset, split] += 1

        foreground[dataset, split].append(
            float(mask.mean())
        )

        if dataset == "HRTEM" and split == "train":

            height, width = mask.shape

            assert height % 256 == 0
            assert width % 256 == 0

            fractions = mask.reshape(
                height // 256, 256,
                width // 256, 256
            ).mean(axis=(1, 3))

            hrtem_patch_counts["total"] += (
                fractions.size
            )

            hrtem_patch_counts["empty"] += int(
                np.sum(fractions == 0)
            )

            hrtem_patch_counts["nonempty"] += int(
                np.sum(fractions > 0)
            )

            hrtem_patch_counts["at_least_1_percent"] += int(
                np.sum(fractions >= 0.01)
            )

            hrtem_patch_counts["at_least_5_percent"] += int(
                np.sum(fractions >= 0.05)
            )

        if index % 50 == 0 or index == len(loader.records):

            print(
                f"Audited {index}/{len(loader.records)}",
                flush=True
            )

    duplicates = [
        records for records in hashes.values()
        if len(records) > 1
    ]

    cross_dataset = [
        group for group in duplicates
        if len({
            r["dataset"] for r in group
        }) > 1
    ]

    cross_split = [
        group for group in duplicates
        if len({
            r["split"] for r in group
        }) > 1
    ]

    print("\n===== EMPS TENSOR CORRESPONDENCE =====")
    print("Verified image-mask pairs:", emps_verified)

    assert emps_verified == 465

    print("\n===== SOURCE RECORD COUNTS =====")

    for (dataset, split), count in sorted(
        counts.items()
    ):
        print(dataset, split, count)

    print("\n===== EXACT DUPLICATE AUDIT =====")

    print("Unique image fingerprints:", len(hashes))
    print("Duplicate image groups:", len(duplicates))
    print("Cross-dataset duplicate groups:", len(cross_dataset))
    print("Cross-split duplicate groups:", len(cross_split))

    for group in cross_split:
        print("CROSS-SPLIT DUPLICATE:", group)

    print("\n===== FOREGROUND STATISTICS =====")

    statistics = {}

    for (dataset, split), values in sorted(
        foreground.items()
    ):

        values = np.asarray(values)

        key = f"{dataset}/{split}"

        statistics[key] = {
            "count": len(values),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "empty_records": int(np.sum(values == 0))
        }

        print(key, statistics[key])

    print("\n===== HRTEM TRAINING PATCH INVENTORY =====")

    for key, value in hrtem_patch_counts.items():

        percentage = (
            100 * value / hrtem_patch_counts["total"]
        )

        print(
            key,
            value,
            f"({percentage:.2f}%)"
        )

    assert hrtem_patch_counts["total"] == 67072

    assert (
        hrtem_patch_counts["empty"]
        + hrtem_patch_counts["nonempty"]
        == hrtem_patch_counts["total"]
    )

    report = {
        "schema_version": 1,
        "total_records": len(loader.records),
        "emps_pairs_verified": emps_verified,
        "unique_image_fingerprints": len(hashes),
        "duplicate_groups": duplicates,
        "cross_dataset_duplicates": cross_dataset,
        "cross_split_duplicates": cross_split,
        "foreground_statistics": statistics,
        "hrtem_training_patch_counts":
            dict(hrtem_patch_counts),
        "fingerprint_scope":
            "Exact preprocessed source arrays, including shape and dtype",
        "limitations": [
            "Different resolutions may conceal duplicates.",
            "Near-duplicates and overlapping crops are not detected.",
            "Acquisition-level independence is not established."
        ],
        "passed": not cross_split
    }

    temporary = OUT.with_suffix(".json.part")

    temporary.write_text(
        json.dumps(report, indent=2, sort_keys=True)
        + "\n"
    )

    temporary.replace(OUT)

    print("\nSaved:", OUT.relative_to(ROOT))

    if cross_split:
        raise RuntimeError(
            "Cross-split duplicates require investigation"
        )

    print("\n===== DATA AUDIT PASSED =====")


if __name__ == "__main__":
    main()
