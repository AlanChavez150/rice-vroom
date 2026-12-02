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
    """

    def __init__(
        self,
        in_channels: int,
        filters: tuple[int, ...] = (32, 64, 128, 128),
        kernel_size: int = 5,
        fc_hidden: int = 64,
        dropout: float = 0.3,
        pool: str = "avgmaxlast",
        nested: bool = False,
    ) -> None:
        super().__init__()
        if pool not in ("avgmax", "avgmaxlast"):
            raise ValueError(f"unknown CNN pooling {pool!r}")
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd to keep the sequence length")
        self.pool = pool

        blocks = []
        for n_filters in filters:
            blocks += [
                nn.Conv1d(in_channels, n_filters, kernel_size, padding=kernel_size // 2, bias=False),
                nn.BatchNorm1d(n_filters),
                nn.ReLU(),
                nn.MaxPool1d(2, ceil_mode=True),  # ceil_mode keeps short windows from shrinking to nothing
            ]
            in_channels = n_filters
        self.features = nn.Sequential(*blocks)
        n_pooled = in_channels * (3 if pool == "avgmaxlast" else 2)
        self.head = classifier_head(n_pooled, fc_hidden, dropout, nested)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        maps = self.features(x.transpose(1, 2))  # Conv1d expects (batch, channels, time)
        parts = [maps.mean(dim=2), maps.amax(dim=2)]
        if self.pool == "avgmaxlast":
            parts.append(maps[:, :, -1])
        return self.head(torch.cat(parts, dim=1))


class GRUNet(nn.Module):
    """GRU: carries a hidden state through the window and classifies the last one (or the mean of all)."""

    def __init__(
        self,
        in_channels: int,
        hidden_size: int = 96,
        num_layers: int = 2,
        fc_hidden: int = 64,
        dropout: float = 0.5,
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
