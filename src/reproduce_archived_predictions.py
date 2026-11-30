"""Reconstruct archived EMPS qualitative predictions without training."""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.numpy import load_file
from skimage.filters import threshold_otsu

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

ARCHIVE = ROOT / "experiments/gpu_100_epochs_checkpoint"
CHECKPOINT = ARCHIVE / "artifacts/best_model.pt"
RESULTS = ARCHIVE / "artifacts/results.json"
SOURCE = ARCHIVE / "train_report.py"

OUTPUT = ROOT / "artifacts/archive_predictions.png"

EXPECTED_SHA256 = (
    "9cc32a686193ac69a00effff8743f0e464"
    "39c1da57a5445db3386ea888dfb14d"
)


def main():
    torch.set_num_threads(2)

    # Verify the frozen scientific checkpoint.
    fingerprint = hashlib.sha256(
        CHECKPOINT.read_bytes()
    ).hexdigest()

    assert fingerprint == EXPECTED_SHA256, (
        "Archived checkpoint fingerprint mismatch"
    )

    print("Archived checkpoint integrity: PASS")

    # Extract the original architecture without executing
    # the archived training or legacy reporting code.
    tree = ast.parse(SOURCE.read_text())

    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"Block", "TinyUNet"}
    ]

    assert [c.name for c in classes] == [
        "Block", "TinyUNet"
    ]

    namespace = {"torch": torch, "nn": nn}

    module = ast.Module(
        body=classes,
        type_ignores=[]
    )

    exec(
        compile(module, str(SOURCE), "exec"),
        namespace
    )

    model = namespace["TinyUNet"]()

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    results = json.loads(RESULTS.read_text())

    assert checkpoint["architecture"] == "TinyUNet"
    assert checkpoint["epochs"] == results["epochs"] == 100
    assert checkpoint["best_epoch"] == results["best_epoch"] == 97

    threshold = float(checkpoint["prediction_threshold"])

    assert threshold == float(results["prediction_threshold"])
    assert threshold == 0.50

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    print("Archived architecture and weights: PASS")
    print("Best epoch:", checkpoint["best_epoch"])
    print("Prediction threshold:", threshold)

    # Reuse the original evaluation preprocessing.
    test = load_file(
        str(ROOT / "data/inputs/eval.safetensors")
    )

    tx = test["images"].astype("float32") / 255.0
    ty = (test["masks"] > 0).astype("uint8")

    assert tx.shape == ty.shape == (99, 1, 256, 256)

    manifest = json.loads(
        (ROOT / "data/inputs/manifest.json").read_text()
    )

    records = [
        r for r in manifest["records"]
        if r["split"] == "eval"
    ]

    assert len(records) == 99

    assert [r["image_id"] for r in records[:2]] == [
        "EMPS:0384c4e782",
        "EMPS:04dbda93f9"
    ]

    print("Evaluation records: PASS")

    # Use the original batch size for inference.
    # Only the first two predictions are plotted.
    with torch.inference_mode():
        probabilities = torch.sigmoid(
            model(torch.from_numpy(tx[:8]))
        ).cpu().numpy()

    predicted = (
        probabilities[:2] >= threshold
    ).astype("uint8")

    otsu = np.stack([
        (img[0] > threshold_otsu(img[0]))
        .astype("uint8")[None]
        if img[0].min() != img[0].max()
        else np.zeros_like(img, dtype="uint8")
        for img in tx[:2]
    ])

    fig, axs = plt.subplots(
        2, 4, figsize=(11, 5.5)
    )

    for j in range(2):
        for k, (arr, title) in enumerate([
            (tx[j, 0], "Image"),
            (ty[j, 0], "Ground truth"),
            (predicted[j, 0], "U-Net"),
            (otsu[j, 0], "Otsu")
        ]):
            axs[j, k].imshow(
                arr, cmap="gray", vmin=0, vmax=1
            )
            axs[j, k].set_title(title)
            axs[j, k].axis("off")

        p = predicted[j].astype(bool)
        t = ty[j].astype(bool)

        intersection = int((p & t).sum())
        denominator = int(p.sum() + t.sum())
        union = denominator - intersection

        dice = (
            2 * intersection / denominator
            if denominator else 1.0
        )

        iou = intersection / union if union else 1.0

        print(
            f"{records[j]['image_id']}: "
            f"Dice={dice:.6f}, IoU={iou:.6f}"
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=130)
    plt.close(fig)

    assert OUTPUT.stat().st_size > 0

    print("Generated:", OUTPUT)
    print("ARCHIVED PREDICTION RECONSTRUCTION: PASS")


if __name__ == "__main__":
    main()
