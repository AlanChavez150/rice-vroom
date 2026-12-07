"""Loss, training epoch, prediction and checkpoints, shared by train.py and test.py."""

import json
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from baselines import Persistence, XGBBaseline
from dataset import Drive, Scaler, WindowDataset, make_loader
from models import build_model
from schema import LABELS


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS


def masked_bce(logits: torch.Tensor, labels: torch.Tensor, fp_cost: float = 1.0) -> torch.Tensor:
    """Binary cross-entropy averaged over the known labels. NaN labels are ignored.

    fp_cost > 1 weights the windows labelled 0 by fp_cost, so that a confident "supported" when the application
    fails (a false positive) costs that many times more than the opposite mistake.
    """
    known = ~torch.isnan(labels)
    targets = torch.nan_to_num(labels)
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if fp_cost != 1.0:
        loss = loss * torch.where(targets > 0.5, 1.0, fp_cost)
    return (loss * known).sum() / known.sum().clamp(min=1)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip_norm: float = 1.0,
    after_step: Callable[[int], None] | None = None,
    fp_cost: float = 1.0,
) -> float:
    """Run one epoch and return the mean training loss. after_step(n) is called after the n-th update."""
    model.train()
    total, count = 0.0, 0
    for step, (x, y) in enumerate(loader, start=1):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = masked_bce(model(x), y, fp_cost)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), clip_norm)  # keeps the GRU's gradients in check
        optimizer.step()
        n_known = int((~torch.isnan(y)).sum())
        total += loss.item() * n_known
        count += n_known
        if after_step:
            after_step(step)
            model.train()
    return total / max(count, 1)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, fp_cost: float = 1.0) -> tuple[np.ndarray, float]:
    """Return the probabilities of every window, in order, and the mean loss (weighted by fp_cost)."""
    model.eval()
    logits = torch.cat([model(x.to(device)).cpu() for x, _ in loader])
    labels = torch.from_numpy(loader.dataset.target_labels())
    return torch.sigmoid(logits).numpy(), masked_bce(logits, labels, fp_cost).item()


def constant_loss(labels: np.ndarray, base_rates: list[float]) -> float:
    """Loss of always predicting the training base rates. A useful model must beat it."""
    logits = torch.logit(torch.tensor(base_rates, dtype=torch.float32), eps=1e-4)
    return masked_bce(logits.expand(len(labels), -1), torch.from_numpy(labels)).item()


def save_checkpoint(path: Path, model: nn.Module, config: dict) -> None:
    """Save the weights with everything needed to rebuild the model and its inputs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    torch.save({"state_dict": state, "config": config}, path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[nn.Module, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    model = build_model(config["model"], **config["model_kwargs"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device), config


def load_run(run_dir: Path, device: torch.device) -> tuple[nn.Module | XGBBaseline | Persistence, dict]:
    """Load the trained model of a run folder, whichever kind it is."""
    config = json.loads((run_dir / "config.json").read_text())
    if config["labels"] != LABELS:
        raise ValueError(f"{run_dir} was trained on different labels: {config['labels']}")
    if config["model"] == "xgb":
        return XGBBaseline.load(run_dir, config["model_kwargs"]), config
    if config["model"] == "persist":
        return Persistence.load(run_dir), config
    return load_checkpoint(run_dir / "best.pt", device)[0], config


def predict_run(
    run_dir: Path,
    drives: list[Drive],
    device: torch.device,
    batch_size: int = 2048,
) -> tuple[np.ndarray, WindowDataset, dict]:
    """Probabilities of a trained run on the windows of drives read with the run's features."""
    model, config = load_run(run_dir, device)
    data = WindowDataset(drives, Scaler(**config["scaler"]), config["features"], config["window"], config["warmup"])
    if not isinstance(model, nn.Module):
        return model.predict(data), data, config
    return predict(model, make_loader(data, batch_size), device)[0], data, config
