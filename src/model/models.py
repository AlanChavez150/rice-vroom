"""The two VROOM architectures and the logistic regression baseline.

All take (batch, window, channels) and return nine logits, one per application-QoS pair. They output logits
rather than probabilities because BCEWithLogitsLoss is more stable; apply torch.sigmoid to get probabilities.
"""

import torch
import torch.nn.functional as F
from torch import nn

from schema import APPS, LABELS, QOS_LEVELS


class Nested(nn.Module):
    """Makes P(720p) >= P(1080p) >= P(4k) for each application, as in the labels.

    The three logits of an application are read as P(720p), P(1080p | 720p) and P(4k | 1080p); the output is
    the logits of P(720p), P(1080p) and P(4k), so the loss and the rest of the code are unchanged.
    """

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        log_p = F.logsigmoid(logits.view(-1, len(APPS), len(QOS_LEVELS))).cumsum(dim=2).clamp(max=-1e-7)
        return (log_p - torch.log(-torch.expm1(log_p))).view(-1, len(LABELS))  # log(p / (1 - p))


def classifier_head(in_features: int, hidden: int, dropout: float, nested: bool) -> nn.Sequential:
    """Fully connected layers shared by both models."""
    layers = [nn.Linear(in_features, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, len(LABELS))]
    if nested:
        layers.append(Nested())
    return nn.Sequential(*layers)


class CNN1D(nn.Module):
    """1D ConvNet: learns local patterns such as a fast signal drop.

    Blocks of Conv1d -> BatchNorm -> ReLU -> MaxPool over time, like the LeNet-5 of Assignment 2 but 1D.
    Average and max pooling over the remaining time steps make the head independent of the window length.
    pool="avgmaxlast" also keeps the most recent step, which plain pooling cannot tell from older ones.
    pool="last" keeps only the most recent step; pool="flatten" passes every remaining step to the head instead, as in LeNet; it then needs the window length.
    pool_blocks: how many of the first conv layers may be followed by MaxPool (default: all).
    pool_every: MaxPool after every n-th conv layer only, e.g. 2 for VGG-style pairs of convs (default: 1).
    batchnorm: BatchNorm after every conv layer (default: on).
    """

    def __init__(
        self,
        in_channels: int,
        filters: tuple[int, ...] = (16, 32, 64),
        kernel_size: int = 5,
        fc_hidden: int = 64,
        dropout: float = 0.3,
        pool: str = "avgmaxlast",
        nested: bool = False,
        pool_blocks: int | None = None,
        pool_every: int = 1,
        window: int | None = None,
        batchnorm: bool = True,
    ) -> None:
        super().__init__()
        if pool not in ("avgmax", "avgmaxlast", "last", "flatten"):
            raise ValueError(f"unknown CNN pooling {pool!r}")
        if pool == "flatten" and window is None:
            raise ValueError("pool='flatten' needs the window length")
        pool_blocks = len(filters) if pool_blocks is None else pool_blocks
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to keep the sequence length")
        self.pool = pool

        blocks = []
        length = window
        for i, n_filters in enumerate(filters):
            blocks.append(nn.Conv1d(in_channels, n_filters, kernel_size, padding=kernel_size // 2, bias=not batchnorm))
            if batchnorm:
                blocks.append(nn.BatchNorm1d(n_filters))
            blocks.append(nn.ReLU())
            if i < pool_blocks and (i + 1) % pool_every == 0:
                blocks.append(nn.MaxPool1d(2, ceil_mode=True))  # ceil_mode keeps short windows from shrinking to nothing
                length = None if length is None else -(-length // 2)
            in_channels = n_filters
        self.features = nn.Sequential(*blocks)
        n_pooled = in_channels * {"avgmax": 2, "avgmaxlast": 3, "last": 1, "flatten": length}[pool]
        self.head = classifier_head(n_pooled, fc_hidden, dropout, nested)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.features(x.transpose(1, 2))  # Conv1d expects (batch, channels, time)
        if self.pool == "flatten":
            return self.head(maps.flatten(1))
        if self.pool == "last":
            return self.head(maps[:, :, -1])
        parts = [maps.mean(dim=2), maps.amax(dim=2)]
        if self.pool == "avgmaxlast":
            parts.append(maps[:, :, -1])
        return self.head(torch.cat(parts, dim=1))


class GRUNet(nn.Module):
    """GRU: carries a hidden state through the window and classifies the last one (or the mean of all)."""

    def __init__(
        self,
        in_channels: int,
        hidden_size: int = 48,
        num_layers: int = 2,
        fc_hidden: int = 64,
        dropout: float = 0.2,
        pool: str = "last",
        nested: bool = False,
    ) -> None:
        super().__init__()
        if pool not in ("last", "mean"):
            raise ValueError(f"unknown GRU pooling {pool!r}")
        self.pool = pool
        self.gru = nn.GRU(
            in_channels,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = classifier_head(hidden_size, fc_hidden, dropout, nested)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs, _ = self.gru(x)
        return self.head(outputs.mean(dim=1) if self.pool == "mean" else outputs[:, -1])


class LogReg(nn.Module):
    """Logistic regression on the flattened window. Baseline, trained like the networks."""

    def __init__(self, in_channels: int, window: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_channels * window, len(LABELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x.flatten(1))


MODELS = {"cnn": CNN1D, "gru": GRUNet, "logreg": LogReg}


def build_model(name: str, **kwargs) -> nn.Module:
    return MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
