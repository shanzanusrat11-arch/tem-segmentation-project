"""Unified source-record loading for multi-domain TEM segmentation."""

import json
import time
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from ncempy.io import dm
from safetensors.numpy import load_file


ROOT = Path(__file__).resolve().parent.parent

EXPERIMENT = (
    ROOT / "experiments/multidomain_finetuning"
)

INPUTS = ROOT / "Data/inputs"


def normalize_uint8(image):
    """Apply source-record min-max normalization."""

    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 2:
        raise ValueError(
            f"Expected 2D image, got {image.shape}"
        )

    if not np.isfinite(image).all():
        raise ValueError("Nonfinite image intensities")

    low = float(image.min())
    high = float(image.max())

    if high <= low:
        raise ValueError("Constant source image")

    normalized = (image - low) / (high - low)

    return np.rint(
        np.clip(normalized, 0, 1) * 255
    ).astype(np.uint8)


class MultiDomainSourceLoader:

    def __init__(self, cache_mib=256):

        self.manifest = json.loads(
            (EXPERIMENT / "multidomain_manifest.json")
            .read_text()
        )

        self.records = self.manifest["records"]

        self.by_id = {
            r["image_id"]: r
            for r in self.records
        }

        assert len(self.by_id) == len(self.records)

        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.cache_limit = int(cache_mib * 1024**2)

        original = json.loads(
            (INPUTS / "manifest.json").read_text()
        )

        self.emps_tensors = {}
        self.emps_index = {}

        for split in ("train", "eval"):

            tensors = load_file(
                str(INPUTS / f"{split}.safetensors")
            )

            records = [
                r for r in original["records"]
                if r["split"] == split
            ]

            assert len(records) == len(tensors["images"])
            assert len(records) == len(tensors["masks"])

            self.emps_tensors[split] = tensors

            for index, record in enumerate(records):

                self.emps_index[record["image_id"]] = (
                    split, index
                )

    def _load_emps(self, record):

        split, index = self.emps_index[
            record["image_id"]
        ]

        tensors = self.emps_tensors[split]

        image = tensors["images"][index, 0]
        mask = tensors["masks"][index, 0]

        return image, mask

    def _load_hrtem(self, record):

        path = ROOT / record["image_path"]

        for attempt in range(1, 4):

            try:
                image = dm.dmReader(str(path))["data"]
                break

            except (ValueError, OSError, EOFError, IndexError) as exc:

                print(
                    f"DM3 READ FAILURE: attempt={attempt}/3 "
                    f"image_id={record['image_id']} "
                    f"path={path} "
                    f"size={path.stat().st_size if path.exists() else 'missing'} "
                    f"error={exc}",
                    flush=True,
                )

                if attempt == 3:
                    raise RuntimeError(
                        f"Unable to read DM3 file: {path}"
                    ) from exc

                time.sleep(2)


        image = normalize_uint8(image)

        with Image.open(
            ROOT / record["label_path"]
        ) as label:

            mask = np.asarray(label)

        if not np.isin(mask, [0, 255]).all():
            raise ValueError(
                "Unexpected HRTEM mask values"
            )

        mask = (mask > 0).astype(np.uint8)

        return image, mask

    def _load_co3o4(self, record):

        index = record["hdf5_index"]

        image_path = ROOT / (
            record["image_path"].split("::")[0]
        )

        label_path = ROOT / (
            record["label_path"].split("::")[0]
        )

        with h5py.File(image_path, "r") as f:
            image = f["images"][index]

        with h5py.File(label_path, "r") as f:
            mask = f["labels"][
                index, :, :, record["foreground_channel"]
            ]

        if not np.isin(mask, [0, 1]).all():
            raise ValueError(
                "Unexpected Co3O4 mask values"
            )

        image = normalize_uint8(image)
        mask = mask.astype(np.uint8)

        return image, mask

    def load(self, image_id):

        if image_id in self.cache:

            self.cache.move_to_end(image_id)

            return self.cache[image_id]

        record = self.by_id[image_id]
        dataset = record["source_dataset"]

        if dataset == "EMPS":
            image, mask = self._load_emps(record)

        elif dataset == "HRTEM":
            image, mask = self._load_hrtem(record)

        elif dataset == "Co3O4":
            image, mask = self._load_co3o4(record)

        else:
            raise ValueError(dataset)

        image = np.ascontiguousarray(image)
        mask = np.ascontiguousarray(mask)

        assert image.ndim == 2
        assert mask.ndim == 2
        assert image.shape == mask.shape
        assert image.dtype == np.uint8
        assert mask.dtype == np.uint8
        assert mask.max() <= 1

        if dataset == "EMPS":

            assert image.shape == (256, 256)

        else:

            assert image.shape == (
                record["height_px"],
                record["width_px"]
            )

        size = image.nbytes + mask.nbytes

        if size <= self.cache_limit:

            while (
                self.cache
                and self.cache_bytes + size
                > self.cache_limit
            ):

                _, (old_image, old_mask) = (
                    self.cache.popitem(last=False)
                )

                self.cache_bytes -= (
                    old_image.nbytes + old_mask.nbytes
                )

            self.cache[image_id] = (image, mask)
            self.cache_bytes += size

        return image, mask


def extract_patch(image, mask, row, col, size=256):
    """Extract an aligned image-mask patch."""

    if row < 0 or col < 0:
        raise ValueError("Negative patch coordinates")

    x = image[row:row+size, col:col+size]
    y = mask[row:row+size, col:col+size]

    if x.shape != (size, size):
        raise ValueError(
            f"Incomplete image patch: {x.shape}"
        )

    if y.shape != (size, size):
        raise ValueError(
            f"Incomplete mask patch: {y.shape}"
        )

    x = x.astype(np.float32)[None, ...] / 255.0
    y = y.astype(np.float32)[None, ...]

    return x, y
