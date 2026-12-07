"""Build a lightweight training patch coordinate index."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from multidomain_data import MultiDomainSourceLoader


ROOT = Path(__file__).resolve().parent.parent

EXP = ROOT / "experiments/multidomain_finetuning"

OUT = EXP / "training_patch_index.json"


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    config = json.loads(
        (EXP / "sampling_config.json").read_text()
    )

    audit = json.loads(
        (EXP / "data_audit.json").read_text()
    )

    assert audit["passed"]

    size = config["patch_size"]
    stride = config["training_stride"]

    assert size == stride == 256

    loader = MultiDomainSourceLoader(
        cache_mib=64
    )

    records = [
        r for r in loader.records
        if r["split"] == "train"
    ]

    assert len(records) == 697

    patches = []
    counts = Counter()
    positive = Counter()
    empty = Counter()

    print("===== BUILDING TRAINING PATCH INDEX =====")

    for i, record in enumerate(records, start=1):

        image_id = record["image_id"]
        dataset = record["source_dataset"]

        image, mask = loader.load(image_id)

        height, width = mask.shape

        assert height % size == 0
        assert width % size == 0

        for row in range(0, height, stride):

            for col in range(0, width, stride):

                target = mask[
                    row:row+size,
                    col:col+size
                ]

                assert target.shape == (size, size)

                pixels = int(
                    target.sum(dtype=np.int64)
                )

                patches.append({
                    "image_id": image_id,
                    "dataset": dataset,
                    "row": row,
                    "col": col,
                    "foreground_pixels": pixels,
                    "split": "train"
                })

                counts[dataset] += 1

                if pixels > 0:
                    positive[dataset] += 1
                else:
                    empty[dataset] += 1

        if i % 50 == 0 or i == len(records):

            print(
                f"Indexed {i}/{len(records)} source records",
                flush=True
            )

    expected = {
        "EMPS": 292,
        "HRTEM": 67072,
        "Co3O4": 512
    }

    assert dict(counts) == expected

    assert len(patches) == 67876

    assert positive["HRTEM"] == 13026
    assert empty["HRTEM"] == 54046

    keys = {
        (
            p["image_id"],
            p["row"],
            p["col"]
        )
        for p in patches
    }

    assert len(keys) == len(patches)

    print("\n===== TRAINING PATCH COUNTS =====")

    for dataset in ["EMPS", "HRTEM", "Co3O4"]:

        print(dataset)
        print("  Total:", counts[dataset])
        print("  Positive:", positive[dataset])
        print("  Empty:", empty[dataset])

    report = {
        "schema_version": 1,
        "patch_size": size,
        "stride": stride,
        "manifest_sha256": sha256(
            EXP / "multidomain_manifest.json"
        ),
        "sampling_config_sha256": sha256(
            EXP / "sampling_config.json"
        ),
        "data_audit_sha256": sha256(
            EXP / "data_audit.json"
        ),
        "total_patches": len(patches),
        "counts": dict(counts),
        "positive_counts": dict(positive),
        "empty_counts": dict(empty),
        "patches": patches
    }

    temporary = OUT.with_suffix(".json.part")

    temporary.write_text(
        json.dumps(
            report,
            separators=(",", ":"),
            sort_keys=True
        ) + "\n"
    )

    temporary.replace(OUT)

    print("\n===== INDEX VERIFICATION =====")
    print("Total patches:", len(patches))
    print("Unique patch coordinates:", len(keys))
    print("Training source records:", len(records))
    print("Validation records included: 0")
    print("Test records included: 0")
    print("Saved:", OUT.relative_to(ROOT))
    print("Index size MiB:", OUT.stat().st_size / 1024**2)

    print("\n===== TRAINING PATCH INDEX PASSED =====")


if __name__ == "__main__":
    main()
