from __future__ import annotations
import math
from typing import Literal, Sequence
from torch import nn
import torch.nn.functional as F
import torch

"""Training-only, threshold-centred continuous anomaly index; not probability."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TailPreservingCalibration:
    threshold: float
    scale: float
    scale_rule: str

    @classmethod
    def fit(cls, training_scores, threshold):
        a = np.asarray(training_scores, dtype=np.float64)
        if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(threshold):
            raise ValueError("finite one-dimensional training scores and threshold required")
        scale = float(np.diff(np.percentile(a, [25, 75]))[0])
        rule = "training_iqr"
        if scale <= 0:
            scale = float(np.ptp(a))
            rule = "training_range_fallback"
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("training scores have no finite positive scale")
        return cls(float(threshold), scale, rule)

    def transform(self, scores):
        a = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError("non-finite scores")
        with np.errstate(over="raise", invalid="raise"):
            margin = (a - self.threshold) / self.scale
            return 0.5 + np.arctan(np.arcsinh(margin)) / np.pi


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    family: str
    bounds: tuple[float | None, float | None]


COMMON_WINDOW_FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("event_count_log1p", "log-count", "activity", (0.0, None)),
    FeatureSpec("observed_bytes_log1p", "log-bytes", "activity", (0.0, None)),
    FeatureSpec("message_length_mean_log1p", "log-bytes", "size", (0.0, None)),
    FeatureSpec("message_length_std_log1p", "log-bytes", "size", (0.0, None)),
    FeatureSpec("iat_mean_log1p_ms", "log-ms", "timing", (0.0, None)),
    FeatureSpec("iat_std_log1p_ms", "log-ms", "timing", (0.0, None)),
    FeatureSpec("iat_p95_log1p_ms", "log-ms", "timing", (0.0, None)),
    FeatureSpec("iat_cv_log1p", "log-ratio", "timing", (0.0, None)),
    FeatureSpec("active_channel_count_log1p", "log-count", "structure", (0.0, None)),
    FeatureSpec("channel_entropy_norm", "fraction", "structure", (0.0, 1.0)),
    FeatureSpec("payload_change_rate", "fraction", "continuity", (0.0, 1.0)),
    FeatureSpec("payload_hamming_mean", "fraction", "continuity", (0.0, 1.0)),
)


def _as_finite_array(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    return array


def validate_feature_matrix(
    values: np.ndarray, specs: Sequence[FeatureSpec], name: str
) -> np.ndarray:
    """Validate the final dimension and frozen bounds of a named feature view."""
    array = _as_finite_array(values, name)
    if array.ndim < 2 or array.shape[-1] != len(specs):
        raise ValueError(f"{name} must end in {len(specs)} features, got {array.shape}")
    for index, spec in enumerate(specs):
        lower, upper = spec.bounds
        column = array[..., index]
        if lower is not None and np.any(column < lower):
            raise ValueError(f"{name}.{spec.name} falls below {lower}")
        if upper is not None and np.any(column > upper):
            raise ValueError(f"{name}.{spec.name} exceeds {upper}")
    return array


def summary_stats(window_features: np.ndarray) -> np.ndarray:
    """Return the frozen 48-D MAMoE view in reducer-major order."""
    array = validate_feature_matrix(window_features, COMMON_WINDOW_FEATURES, "window_features")
    if array.ndim != 3:
        raise ValueError(f"window_features must have shape (N,T,12), got {array.shape}")
    return np.concatenate(
        (array.mean(axis=1), array.std(axis=1), array.min(axis=1), array.max(axis=1)),
        axis=1,
    )


def scope_residual_descriptor(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Summarise all next-window residuals as mean, p95 and max per feature."""
    pred = _as_finite_array(prediction, "prediction")
    truth = _as_finite_array(target, "target")
    if pred.shape != truth.shape or pred.ndim != 3:
        raise ValueError(
            f"prediction and target must share shape (N,T,D), got {pred.shape}/{truth.shape}"
        )
    if pred.shape[-1] != len(COMMON_WINDOW_FEATURES):
        raise ValueError(f"SCOPE requires {len(COMMON_WINDOW_FEATURES)} common features")
    squared = (pred - truth) ** 2
    return np.concatenate(
        (squared.mean(axis=1), np.percentile(squared, 95, axis=1), squared.max(axis=1)),
        axis=1,
    )


class LRUSequenceBranch(nn.Module):
    """Diagonal LRU branch returning an output at every input position."""

    def __init__(
        self, dim: int, state: int, r_min: float, r_max: float, phase_max: float = math.pi / 2
    ):
        super().__init__()
        radius = torch.sqrt(torch.rand(state) * (r_max**2 - r_min**2) + r_min**2)
        self.nu_log = nn.Parameter(torch.log(-torch.log(radius)))
        self.theta_log = nn.Parameter(torch.log(torch.rand(state) * phase_max + 1e-4))
        self.B_re = nn.Parameter(torch.randn(state, dim) / math.sqrt(2 * dim))
        self.B_im = nn.Parameter(torch.randn(state, dim) / math.sqrt(2 * dim))
        self.C_re = nn.Parameter(torch.randn(dim, state) / math.sqrt(state))
        self.C_im = nn.Parameter(torch.randn(dim, state) / math.sqrt(state))
        self.D = nn.Parameter(torch.randn(dim) / math.sqrt(dim))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError("LRU inputs must have shape (batch,time,features)")
        radius = torch.exp(-torch.exp(self.nu_log))
        lam = torch.polar(radius, torch.exp(self.theta_log))
        gamma = torch.sqrt(torch.clamp(1.0 - radius.square(), min=1e-6))
        projected = torch.complex(inputs @ self.B_re.T, inputs @ self.B_im.T) * gamma
        readout = torch.complex(self.C_re, self.C_im)
        state = torch.zeros(
            inputs.shape[0],
            self.nu_log.shape[0],
            dtype=torch.complex64,
            device=inputs.device,
        )
        outputs = []
        for position in range(inputs.shape[1]):
            state = lam * state + projected[:, position]
            value = (state @ readout.T).real + self.D * inputs[:, position]
            outputs.append(value)
        return torch.stack(outputs, dim=1)


class RedesignedSCOPE(nn.Module):
    """Common-feature LRU that predicts every next window in a sequence."""

    SLOW_RANGE = ((0.90, 0.999),)
    MULTI_RANGES = ((0.20, 0.60), (0.60, 0.90), (0.90, 0.999))

    def __init__(
        self,
        feature_dim: int = len(COMMON_WINDOW_FEATURES),
        embed: int = 24,
        state: int = 48,
        hidden: int = 96,
        ranges: tuple[tuple[float, float], ...] = SLOW_RANGE,
    ):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.in_proj = nn.Sequential(nn.Linear(self.feature_dim, embed), nn.Tanh())
        self.branches = nn.ModuleList(
            LRUSequenceBranch(embed, state, lower, upper) for lower, upper in ranges
        )
        self.head = nn.Sequential(
            nn.Linear(len(ranges) * embed, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.feature_dim),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Predict the window following every history position."""
        if history.ndim != 3 or history.shape[-1] != self.feature_dim:
            raise ValueError(
                f"history must have shape (batch,time,{self.feature_dim}), got {tuple(history.shape)}"
            )
        embedded = self.in_proj(history)
        states = torch.cat([branch(embedded) for branch in self.branches], dim=-1)
        return self.head(states)

    def sequence_predictions(self, sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For T windows return T-1 predictions and their aligned targets."""
        if sequence.ndim != 3 or sequence.shape[1] < 2:
            raise ValueError("sequence must have shape (batch,T,features) with T>=2")
        return self(sequence[:, :-1]), sequence[:, 1:]
