"""Lazy TEM patch dataset and deterministic balanced batch sampler."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import Dataset, Sampler

from multidomain_data import (
    MultiDomainSourceLoader,
    extract_patch
)


ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/multidomain_finetuning"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MultiDomainPatchDataset(Dataset):

    def __init__(self, cache_mib=256, augment=True):

        self.config = json.loads(
            (EXP / "sampling_config.json").read_text()
        )

        index = json.loads(
            (EXP / "training_patch_index.json").read_text()
        )

        for field, filename in [
            ("manifest_sha256", "multidomain_manifest.json"),
            ("sampling_config_sha256", "sampling_config.json"),
            ("data_audit_sha256", "data_audit.json")
        ]:
            assert index[field] == sha256(EXP / filename), (
                f"Stale patch index: {filename}"
            )

        self.patches = index["patches"]

        self.loader = MultiDomainSourceLoader(
            cache_mib=cache_mib
        )

        self.augment = augment
        self.size = self.config["patch_size"]

        assert len(self.patches) == 67876

        for patch in self.patches:

            record = self.loader.by_id[
                patch["image_id"]
            ]

            assert record["split"] == "train"
            assert patch["split"] == "train"

            assert (
                record["source_dataset"]
                == patch["dataset"]
            )

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, key):

        if isinstance(key, tuple):
            index, augmentation_seed = key
        else:
            index = key
            augmentation_seed = index

        patch = self.patches[index]

        image, mask = self.loader.load(
            patch["image_id"]
        )

        x, y = extract_patch(
            image,
            mask,
            patch["row"],
            patch["col"],
            self.size
        )

        assert int(y.sum()) == patch["foreground_pixels"]

        if self.augment:

            rng = np.random.default_rng(
                augmentation_seed
            )

            options = self.config["augmentation"]

            if (
                options["horizontal_flip"]
                and rng.random() < 0.5
            ):
                x = np.flip(x, axis=2)
                y = np.flip(y, axis=2)

            if (
                options["vertical_flip"]
                and rng.random() < 0.5
            ):
                x = np.flip(x, axis=1)
                y = np.flip(y, axis=1)

            if options["rotation_90"]:

                k = int(rng.integers(0, 4))

                x = np.rot90(
                    x, k=k, axes=(1, 2)
                )

                y = np.rot90(
                    y, k=k, axes=(1, 2)
                )

        x = torch.from_numpy(
            np.ascontiguousarray(x)
        )

        y = torch.from_numpy(
            np.ascontiguousarray(y)
        )

        return {
            "image": x,
            "mask": y,
            "dataset": patch["dataset"],
            "image_id": patch["image_id"],
            "patch_index": index,
            "foreground_pixels":
                patch["foreground_pixels"]
        }


class BalancedBatchSampler(Sampler):

    def __init__(self, dataset):

        self.dataset = dataset
        self.config = dataset.config
        self.seed = self.config["seed"]
        self.epoch = 0

        self.per_domain = (
            self.config[
                "samples_per_domain_per_epoch"
            ]
        )

        self.per_batch = (
            self.config[
                "samples_per_domain_per_batch"
            ]
        )

        assert self.per_domain % self.per_batch == 0
        assert self.per_batch % 2 == 0

        assert self.config["batch_size"] == (
            3 * self.per_batch
        )

        assert (
            self.config["hrtem_positive_fraction"]
            == 0.5
        )

        assert (
            self.config["hrtem_positive_definition"]
            == "any_foreground"
        )

        self.batches = (
            self.per_domain // self.per_batch
        )

        self.emps = []
        self.co3o4 = []
        self.hrtem_positive = []
        self.hrtem_empty = []

        for i, patch in enumerate(dataset.patches):

            domain = patch["dataset"]

            if domain == "EMPS":
                self.emps.append(i)

            elif domain == "Co3O4":
                self.co3o4.append(i)

            elif domain == "HRTEM":

                if patch["foreground_pixels"] > 0:
                    self.hrtem_positive.append(i)
                else:
                    self.hrtem_empty.append(i)

            else:
                raise ValueError(domain)

        assert len(self.emps) == 292
        assert len(self.co3o4) == 512
        assert len(self.hrtem_positive) == 13026
        assert len(self.hrtem_empty) == 54046

    def set_epoch(self, epoch):

        assert epoch >= 0

        self.epoch = int(epoch)

    def __len__(self):
        return self.batches

    @staticmethod
    def sample_cycle(pool, count, rng):

        result = []

        while len(result) < count:

            shuffled = rng.permutation(
                pool
            ).tolist()

            remaining = count - len(result)

            result.extend(
                shuffled[:remaining]
            )

        return result

    def __iter__(self):

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, self.epoch]
            )
        )

        emps = self.sample_cycle(
            self.emps, self.per_domain, rng
        )

        co3o4 = self.sample_cycle(
            self.co3o4, self.per_domain, rng
        )

        positive = self.sample_cycle(
            self.hrtem_positive,
            self.per_domain // 2,
            rng
        )

        empty = self.sample_cycle(
            self.hrtem_empty,
            self.per_domain // 2,
            rng
        )

        half = self.per_batch // 2

        for batch in range(self.batches):

            start = batch * self.per_batch
            stop = start + self.per_batch

            hstart = batch * half
            hstop = hstart + half

            indices = (
                emps[start:stop]
                + co3o4[start:stop]
                + positive[hstart:hstop]
                + empty[hstart:hstop]
            )

            rng.shuffle(indices)

            counts = Counter(
                self.dataset.patches[i]["dataset"]
                for i in indices
            )

            assert all(
                counts[d] == self.per_batch
                for d in ["EMPS", "HRTEM", "Co3O4"]
            )

            yield [
                (
                    int(i),
                    int(rng.integers(0, 2**32))
                )
                for i in indices
            ]
