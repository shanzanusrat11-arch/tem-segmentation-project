"""Verify pretrained DINOv2 and reusable TEM pipeline components."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader

from dinov2_model import DINOv2Segmentation
from multidomain_sampler import (
    MultiDomainPatchDataset,
    BalancedBatchSampler,
)
from multidomain_validation import validate
from train_report import combined_loss

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments/dinov2_segmentation"

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

assert torch.cuda.is_available()

device = torch.device("cuda")

torch.cuda.manual_seed_all(42)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print("PyTorch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))

print("\n===== LOADING DINOV2 =====")

model = DINOv2Segmentation().to(device)

counts = model.parameter_counts()

print(json.dumps(counts, indent=2))

assert counts["frozen"] > 20_000_000
assert counts["trainable"] > 0

assert all(
    not p.requires_grad
    for p in model.encoder.parameters()
)

encoder_before = {
    k: v.detach().cpu().clone()
    for k, v in model.encoder.state_dict().items()
}

decoder_before = {
    k: v.detach().cpu().clone()
    for k, v in model.named_parameters()
    if v.requires_grad
}

optimizer = torch.optim.Adam(
    [p for p in model.parameters() if p.requires_grad],
    lr=1e-4,
)

print("\n===== LOADING EXISTING BALANCED SAMPLER =====")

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

print("Batches per epoch:", len(sampler))

model.train()

assert not model.encoder.training

torch.cuda.reset_peak_memory_stats()

times = []
losses = []

print("\n===== REAL DATA TRAINING CHECK =====")

for step, batch in enumerate(loader, start=1):

    start = time.perf_counter()

    x = batch["image"].to(device)
    y = batch["mask"].to(device)

    assert x.shape == (12, 1, 256, 256)
    assert y.shape == x.shape

    optimizer.zero_grad(set_to_none=True)

    logits = model(x)

    assert logits.shape == y.shape
    assert torch.isfinite(logits).all()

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

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    times.append(elapsed)
    losses.append(float(loss.item()))

    print(
        f"Batch {step}: "
        f"loss={loss.item():.6f}, "
        f"seconds={elapsed:.3f}",
        flush=True,
    )

    if step == 8:
        break

assert len(times) == 8

for name, value in model.encoder.state_dict().items():

    assert torch.equal(
        value.detach().cpu(),
        encoder_before[name],
    ), name

changed = sum(
    not torch.equal(
        p.detach().cpu(),
        decoder_before[name],
    )
    for name, p in model.named_parameters()
    if p.requires_grad
)

assert changed > 0

print("Changed decoder tensors:", changed)
print("Frozen encoder unchanged: True")

print("\n===== VALIDATION COMPATIBILITY CHECK =====")

torch.cuda.synchronize()

start = time.perf_counter()

validation = validate(
    model,
    dataset.loader,
    device,
    pilot=True,
    threshold=0.5,
    batch_size=12,
)

torch.cuda.synchronize()

validation_seconds = time.perf_counter() - start

assert sum(
    d["records"]
    for d in validation["domains"].values()
) == 27

for name, value in model.encoder.state_dict().items():

    assert torch.equal(
        value.detach().cpu(),
        encoder_before[name],
    ), name

validation_patches = sum(
    d["patches"]
    for d in validation["domains"].values()
)

result = {
    "parameter_counts": counts,
    "training_batches": len(times),
    "training_losses": losses,
    "training_batch_seconds": times,
    "mean_batch_seconds_excluding_first": float(
        np.mean(times[1:])
    ),
    "pilot_validation_seconds": validation_seconds,
    "pilot_validation_patches": validation_patches,
    "pilot_validation_macro_dice": validation["macro_dice"],
    "peak_gpu_memory_gib": (
        torch.cuda.max_memory_allocated() / 1024**3
    ),
    "changed_decoder_tensors": changed,
    "encoder_unchanged": True,
    "test_evaluation_performed": False,
}

path = EXP / "provenance/gpu_verification.json"

path.write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)

print("\n===== GPU VERIFICATION SUMMARY =====")
print(json.dumps(result, indent=2))

print("\n===== DINOV2 GPU VERIFICATION PASSED =====")
