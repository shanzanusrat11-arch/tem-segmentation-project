"""Atomic epoch-level training checkpoint management."""

import random

import numpy as np
import torch


def cpu_copy(value):

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()

    if isinstance(value, dict):
        return {
            key: cpu_copy(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [cpu_copy(item) for item in value]

    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)

    return value


def capture_rng():

    numpy_state = np.random.get_state()

    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4])
        },
        "torch": torch.get_rng_state(),
        "cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        )
    }


def restore_rng(state):

    random.setstate(state["python"])

    n = state["numpy"]

    np.random.set_state((
        n["algorithm"],
        np.asarray(n["keys"], dtype=np.uint32),
        n["position"],
        n["has_gauss"],
        n["cached_gaussian"]
    ))

    torch.set_rng_state(state["torch"])

    if state["cuda"]:

        assert torch.cuda.is_available()

        assert len(state["cuda"]) == (
            torch.cuda.device_count()
        )

        torch.cuda.set_rng_state_all(
            state["cuda"]
        )


def save_resume(
    path,
    model,
    optimizer,
    epoch,
    history,
    best_epoch,
    best_score,
    best_state,
    config
):

    payload = {
        "schema_version": 1,
        "completed_epoch": int(epoch),
        "model_state_dict": cpu_copy(
            model.state_dict()
        ),
        "optimizer_state_dict": cpu_copy(
            optimizer.state_dict()
        ),
        "history": history,
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "best_state": cpu_copy(best_state),
        "config": config,
        "rng": capture_rng()
    }

    temporary = path.with_suffix(".pt.part")

    torch.save(payload, temporary)

    temporary.replace(path)


def load_resume(
    path,
    model,
    optimizer,
    config
):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["schema_version"] == 1

    assert checkpoint["config"] == config, (
        "Resume configuration mismatch"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    restore_rng(checkpoint["rng"])

    assert len(checkpoint["history"]) == (
        checkpoint["completed_epoch"]
    )

    return checkpoint
