"""EMPS-only continuation control with matched optimizer updates."""

import numpy as np

from torch.utils.data import Sampler


class EMPSControlBatchSampler(Sampler):

    def __init__(self, dataset):

        self.dataset = dataset
        self.seed = 42
        self.epoch = 0

        self.batch_size = 12
        self.batches = 128

        self.samples_per_epoch = (
            self.batch_size * self.batches
        )

        self.pool = np.asarray(
            [
                index
                for index, patch in enumerate(dataset.patches)
                if patch["dataset"] == "EMPS"
                and patch["split"] == "train"
            ],
            dtype=np.int64
        )

        assert len(self.pool) == 292

    def set_epoch(self, epoch):

        self.epoch = int(epoch)

    def __len__(self):

        return self.batches

    def __iter__(self):

        rng = np.random.default_rng(
            np.random.SeedSequence(
                [self.seed, self.epoch]
            )
        )

        selections = []

        remaining = self.samples_per_epoch

        while remaining > 0:

            cycle = rng.permutation(self.pool)

            take = min(
                remaining,
                len(cycle)
            )

            selections.extend(
                cycle[:take].tolist()
            )

            remaining -= take

        assert len(selections) == self.samples_per_epoch

        for start in range(
            0,
            len(selections),
            self.batch_size
        ):

            indices = selections[
                start:start + self.batch_size
            ]

            batch = [
                (
                    int(index),
                    int(rng.integers(0, 2**32))
                )
                for index in indices
            ]

            assert len(batch) == self.batch_size

            yield batch
