"""Build a deterministic, group-aware multi-domain manifest."""

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "Data/Database/microscopy.db"
EMPS_MANIFEST = ROOT / "Data/inputs/manifest.json"

OUT = (
    ROOT / "experiments/multidomain_finetuning"
    / "multidomain_manifest.json"
)

SEED = 42

HRTEM_VALIDATION = {
    "2021_12_15 5nm Au nanoparticles on 5nm SiN",
}

HRTEM_TEST = {
    "2021_10_06 20nm Au nanoparticles on UTC",
    "2022_06_15 5nm Au nanoparticle on UTC noise series",
}

HRTEM_TRAIN = {
    "2022_02_02 5nm Ag nanoparticles on UTC",
    "2021_08_26 5nm Au nanoparticles on C/Ultrathin Carbon",
    "2021_09_02 10nm Au nanoparticles on UT C",
    "2021_10_06 2p2nm Au nanoparticles on UTC",
    "2021_10_06 5nm Au nanoparticles on UTC",
    "2022_10_25 5nm Au nanoparticles on UTC",
    "2022_11_09 5nm Au nanoparticles on UTC",
    "2023_01_23 5nm CdSe nanoparticles on UTC",
}

CO3O4_SPLITS = {
    0: "train",
    1: "validation",
    2: "test",
    3: "train",
}

EXPECTED = {
    "EMPS": {
        "train": 292,
        "validation": 74,
        "test": 99,
    },
    "HRTEM": {
        "train": 277,
        "validation": 68,
        "test": 62,
    },
    "Co3O4": {
        "train": 128,
        "validation": 64,
        "test": 64,
    },
}


def main():

    original_bytes = EMPS_MANIFEST.read_bytes()
    original = json.loads(original_bytes)

    emps = {
        r["image_id"]: r
        for r in original["records"]
    }

    assert len(emps) == 465

    assert not HRTEM_TRAIN & HRTEM_VALIDATION
    assert not HRTEM_TRAIN & HRTEM_TEST
    assert not HRTEM_VALIDATION & HRTEM_TEST

    folder_splits = {
        **{g: "train" for g in HRTEM_TRAIN},
        **{g: "validation" for g in HRTEM_VALIDATION},
        **{g: "test" for g in HRTEM_TEST},
    }

    with closing(sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    )) as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT image_id, source_dataset,
                   image_path, label_path,
                   width_px, height_px,
                   material, label_type,
                   source_folder
            FROM images
            ORDER BY source_dataset, image_id
        """).fetchall()

    assert len(rows) == 1128

    records = []

    for row in rows:

        item = dict(row)
        dataset = item["source_dataset"]
        image_id = item["image_id"]

        if dataset == "EMPS":

            r = emps[image_id]

            assert r["image_path"] == item["image_path"]
            assert r["label_path"] == item["label_path"]

            if r["split"] == "eval":
                split = "test"
            elif r["fold"] == 0:
                split = "validation"
            else:
                split = "train"

            item["group_id"] = (
                "EMPS:" + r["group_id"]
            )

            item["original_fold"] = r["fold"]
            item["pixel_sha256"] = r["pixel_sha256"]

        elif dataset == "HRTEM":

            folder = item["source_folder"]
            split = folder_splits[folder]

            item["group_id"] = "HRTEM:" + folder

        elif dataset == "Co3O4":

            index = int(image_id.split(":")[-1])

            assert 0 <= index < 256

            assert item["image_path"].endswith(
                f"::images[{index}]"
            )

            assert item["label_path"].endswith(
                f"::labels[{index}]"
            )

            parent = index // 64

            split = CO3O4_SPLITS[parent]

            item["group_id"] = (
                f"Co3O4_parent_{parent+1:02d}"
            )

            item["hdf5_index"] = index
            item["foreground_channel"] = 1

        else:
            raise ValueError(
                f"Unknown dataset: {dataset}"
            )

        item["split"] = split

        for field in ("image_path", "label_path"):
            physical_path = item[field].split("::")[0]
            assert (ROOT / physical_path).is_file(), (
                f"Missing file: {physical_path}"
            )

        records.append(item)

    ids = [r["image_id"] for r in records]

    assert len(ids) == len(set(ids)) == 1128

    counts = Counter(
        (r["source_dataset"], r["split"])
        for r in records
    )

    print("===== MULTI-DOMAIN SPLIT COUNTS =====")

    for dataset, splits in EXPECTED.items():
        for split, expected in splits.items():

            actual = counts[dataset, split]

            assert actual == expected, (
                dataset, split, actual, expected
            )

            print(dataset, split, actual)

    group_splits = {}

    for r in records:

        group = r["group_id"]
        split = r["split"]

        if group in group_splits:
            assert group_splits[group] == split, (
                f"GROUP LEAKAGE: {group}"
            )

        group_splits[group] = split

    print("\n===== GROUP COUNTS =====")

    for dataset in EXPECTED:
        for split in ("train", "validation", "test"):

            groups = {
                r["group_id"]
                for r in records
                if r["source_dataset"] == dataset
                and r["split"] == split
            }

            print(dataset, split, len(groups))

    print("\n===== TOTAL SPLIT COUNTS =====")

    totals = Counter(r["split"] for r in records)

    assert dict(totals) == {
        "train": 697,
        "validation": 206,
        "test": 225,
    }

    for split in ("train", "validation", "test"):
        print(split, totals[split])

    manifest = {
        "schema_version": 1,
        "seed": SEED,
        "total_records": len(records),
        "split_counts": dict(totals),
        "original_emps_manifest_sha256":
            hashlib.sha256(original_bytes).hexdigest(),
        "grouping_notes": {
            "EMPS":
                "Preserved original filename and pixel groups.",
            "HRTEM":
                "Source-folder groups; previously evaluated.",
            "Co3O4":
                "Inferred 64-patch parent groups supported "
                "by visual and boundary continuity analysis.",
        },
        "limitations": [
            "Acquisition-level independence is not guaranteed.",
            "HRTEM validation and test contain Au only.",
            "Co3O4 test contains one inferred parent image.",
            "EMPS and HRTEM were previously evaluated.",
            "Cross-dataset duplicate audit remains pending.",
        ],
        "records": records,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)

    temporary = OUT.with_suffix(".json.part")

    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
        + "\n"
    )

    temporary.replace(OUT)

    print("\nPASS: All records accounted for")
    print("PASS: No derived-group split overlap")
    print("PASS: Original EMPS assignments preserved")
    print("Saved:", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
