from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
)
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


EPS = 1e-8


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_probabilities(probs: np.ndarray) -> np.ndarray:
    values = np.asarray(probs, dtype=np.float64)
    values = np.clip(values, 0.0, None)
    denominator = values.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0):
        raise ValueError("Each probability row must have positive mass")
    return values / denominator


def mix_probabilities(
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    alpha_weight: np.ndarray,
) -> np.ndarray:
    sentinel = normalize_probabilities(sentinel_probs)
    alpha = normalize_probabilities(alpha_probs)
    weight = np.asarray(alpha_weight, dtype=np.float64).reshape(-1, 1)
    if len(weight) != len(sentinel):
        raise ValueError("alpha_weight length does not match probabilities")
    if np.any((weight < 0) | (weight > 1)):
        raise ValueError("alpha_weight must be in [0, 1]")
    return normalize_probabilities((1.0 - weight) * sentinel + weight * alpha)


def probability_diagnostics(probs: np.ndarray) -> dict[str, np.ndarray]:
    probs = normalize_probabilities(probs)
    order = np.sort(probs, axis=1)
    return {
        "pred": probs.argmax(axis=1),
        "confidence": probs.max(axis=1),
        "margin": order[:, -1] - order[:, -2],
        "entropy": -(
            probs * np.log(np.clip(probs, EPS, 1.0))
        ).sum(axis=1)
        / math.log(probs.shape[1]),
    }


def build_router_features(
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    context: pd.DataFrame | None = None,
    include_context: bool = False,
) -> pd.DataFrame:
    sentinel = normalize_probabilities(sentinel_probs)
    alpha = normalize_probabilities(alpha_probs)
    sent_diag = probability_diagnostics(sentinel)
    alpha_diag = probability_diagnostics(alpha)

    data: dict[str, np.ndarray] = {}
    for class_index in range(sentinel.shape[1]):
        data[f"sent_prob_{class_index}"] = sentinel[:, class_index]
        data[f"alpha_prob_{class_index}"] = alpha[:, class_index]
        data[f"prob_diff_{class_index}"] = (
            alpha[:, class_index] - sentinel[:, class_index]
        )
    data.update(
        {
            "sent_conf": sent_diag["confidence"],
            "alpha_conf": alpha_diag["confidence"],
            "sent_margin": sent_diag["margin"],
            "alpha_margin": alpha_diag["margin"],
            "sent_entropy": sent_diag["entropy"],
            "alpha_entropy": alpha_diag["entropy"],
            "conf_gap_alpha_minus_sent": (
                alpha_diag["confidence"] - sent_diag["confidence"]
            ),
            "entropy_gap_alpha_minus_sent": (
                alpha_diag["entropy"] - sent_diag["entropy"]
            ),
            "experts_agree": (
                sent_diag["pred"] == alpha_diag["pred"]
            ).astype(np.float32),
        }
    )

    if include_context:
        if context is None:
            raise ValueError("context is required when include_context=True")
        if len(context) != len(sentinel):
            raise ValueError("context length does not match probabilities")
        size_source = next(
            (
                column
                for column in [
                    "total_pixels_reconstructed_meta_recon",
                    "total_pixels_parcel_meta_sent",
                    "pixels_count_meta_sent",
                    "dominant_pixels_meta_recon",
                ]
                if column in context.columns
            ),
            None,
        )
        pixels = (
            pd.to_numeric(context[size_source], errors="coerce")
            .fillna(0)
            .to_numpy(dtype=np.float64)
            if size_source
            else np.zeros(len(context), dtype=np.float64)
        )

        def numeric(column: str, default: float) -> np.ndarray:
            if column not in context.columns:
                return np.full(len(context), default, dtype=np.float64)
            return (
                pd.to_numeric(context[column], errors="coerce")
                .fillna(default)
                .to_numpy(dtype=np.float64)
            )

        data.update(
            {
                "log1p_parcel_pixels": np.log1p(pixels),
                "sent_std_mean_all": numeric("sent_std_mean_all", 0.0),
                "sent_std_max_all": numeric("sent_std_max_all", 0.0),
                "alph_std_mean_all": numeric("alph_std_mean_all", 0.0),
                "alph_std_max_all": numeric("alph_std_max_all", 0.0),
                "dominant_pixel_share": numeric(
                    "dominant_pixel_share_meta_recon", 1.0
                ),
                "is_reconstructed": numeric(
                    "is_reconstructed_meta_recon", 0.0
                ),
            }
        )
    return pd.DataFrame(data)


def apply_expert_dropout(
    batch_size: int,
    dropout_probability: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 <= dropout_probability < 1.0:
        raise ValueError("dropout_probability must be in [0, 1)")
    shape = (batch_size, 1)
    if dropout_probability == 0:
        ones = torch.ones(shape, device=device)
        return ones, ones.clone()
    sentinel_mask = (
        torch.rand(shape, generator=generator, device=device)
        >= dropout_probability
    ).float()
    alpha_mask = (
        torch.rand(shape, generator=generator, device=device)
        >= dropout_probability
    ).float()
    both_missing = (sentinel_mask + alpha_mask) == 0
    if both_missing.any():
        restore_alpha = (
            torch.rand(shape, generator=generator, device=device) >= 0.5
        ).float()
        sentinel_mask = torch.where(
            both_missing, 1.0 - restore_alpha, sentinel_mask
        )
        alpha_mask = torch.where(both_missing, restore_alpha, alpha_mask)
    return sentinel_mask, alpha_mask


def feature_dropout_groups(
    columns: list[str],
) -> tuple[list[int], list[int], list[int]]:
    sentinel_names = {
        "sent_conf",
        "sent_margin",
        "sent_entropy",
        "sent_std_mean_all",
        "sent_std_max_all",
    }
    alpha_names = {
        "alpha_conf",
        "alpha_margin",
        "alpha_entropy",
        "alph_std_mean_all",
        "alph_std_max_all",
    }
    joint_names = {
        "conf_gap_alpha_minus_sent",
        "entropy_gap_alpha_minus_sent",
        "experts_agree",
    }
    sentinel_indices = []
    alpha_indices = []
    joint_indices = []
    for index, column in enumerate(columns):
        if column.startswith("sent_prob_") or column in sentinel_names:
            sentinel_indices.append(index)
        elif column.startswith("alpha_prob_") or column in alpha_names:
            alpha_indices.append(index)
        elif column.startswith("prob_diff_") or column in joint_names:
            joint_indices.append(index)
    return sentinel_indices, alpha_indices, joint_indices


def apply_feature_expert_dropout(
    features: torch.Tensor,
    sentinel_mask: torch.Tensor,
    alpha_mask: torch.Tensor,
    groups: tuple[list[int], list[int], list[int]],
) -> torch.Tensor:
    sentinel_indices, alpha_indices, joint_indices = groups
    output = features.clone()
    if sentinel_indices:
        output[:, sentinel_indices] *= sentinel_mask
    if alpha_indices:
        output[:, alpha_indices] *= alpha_mask
    if joint_indices:
        output[:, joint_indices] *= sentinel_mask * alpha_mask
    return output


def torch_mix_probabilities(
    sentinel_probs: torch.Tensor,
    alpha_probs: torch.Tensor,
    alpha_weight: torch.Tensor,
    sentinel_mask: torch.Tensor | None = None,
    alpha_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if sentinel_mask is None:
        sentinel_mask = torch.ones_like(alpha_weight)
    if alpha_mask is None:
        alpha_mask = torch.ones_like(alpha_weight)
    sentinel_coefficient = (1.0 - alpha_weight) * sentinel_mask
    alpha_coefficient = alpha_weight * alpha_mask
    denominator = (sentinel_coefficient + alpha_coefficient).clamp_min(EPS)
    mixture = (
        sentinel_coefficient * sentinel_probs
        + alpha_coefficient * alpha_probs
    ) / denominator
    return mixture.clamp_min(EPS) / mixture.sum(
        dim=1, keepdim=True
    ).clamp_min(EPS)


def expected_calibration_error(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, pd.DataFrame]:
    probs = normalize_probabilities(probs)
    predictions = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = predictions == np.asarray(y_true)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows = []
    for index in range(n_bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper
            if index == n_bins - 1
            else confidence < upper
        )
        count = int(mask.sum())
        if count == 0:
            continue
        accuracy = float(correct[mask].mean())
        mean_confidence = float(confidence[mask].mean())
        gap = abs(accuracy - mean_confidence)
        ece += count / len(y_true) * gap
        rows.append(
            {
                "bin": index + 1,
                "lower": lower,
                "upper": upper,
                "n": count,
                "accuracy": accuracy,
                "confidence": mean_confidence,
                "absolute_gap": gap,
            }
        )
    return float(ece), pd.DataFrame(rows)


def multiclass_brier_score(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> float:
    probs = normalize_probabilities(probs)
    target = np.eye(probs.shape[1], dtype=np.float64)[
        np.asarray(y_true, dtype=int)
    ]
    return float(np.mean(np.sum((probs - target) ** 2, axis=1)))


def classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
) -> dict[str, float]:
    probs = normalize_probabilities(probs)
    predictions = probs.argmax(axis=1)
    ece, _ = expected_calibration_error(y_true, probs)
    return {
        "macro_f1": float(f1_score(y_true, predictions, average="macro")),
        "weighted_f1": float(
            f1_score(y_true, predictions, average="weighted")
        ),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "kappa": float(cohen_kappa_score(y_true, predictions)),
        "nll": float(
            log_loss(
                y_true,
                probs,
                labels=np.arange(probs.shape[1]),
            )
        ),
        "brier": multiclass_brier_score(y_true, probs),
        "ece": ece,
    }


def oracle_complementarity(
    y_true: np.ndarray,
    sentinel_pred: np.ndarray,
    alpha_pred: np.ndarray,
) -> dict[str, int]:
    y_true = np.asarray(y_true)
    sentinel_correct = np.asarray(sentinel_pred) == y_true
    alpha_correct = np.asarray(alpha_pred) == y_true
    return {
        "both_correct": int((sentinel_correct & alpha_correct).sum()),
        "sentinel_only": int((sentinel_correct & ~alpha_correct).sum()),
        "alpha_only": int((~sentinel_correct & alpha_correct).sum()),
        "neither_correct": int((~sentinel_correct & ~alpha_correct).sum()),
    }


def routing_accuracy(
    y_true: np.ndarray,
    sentinel_pred: np.ndarray,
    alpha_pred: np.ndarray,
    alpha_weight: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    y_true = np.asarray(y_true)
    sentinel_correct = np.asarray(sentinel_pred) == y_true
    alpha_correct = np.asarray(alpha_pred) == y_true
    routable = sentinel_correct ^ alpha_correct
    prefer_alpha = np.asarray(alpha_weight) >= threshold
    correct_route = (
        (prefer_alpha & alpha_correct)
        | (~prefer_alpha & sentinel_correct)
    ) & routable
    count = int(routable.sum())
    return {
        "n_routable": count,
        "n_routed_correctly": int(correct_route.sum()),
        "routing_accuracy": (
            float(correct_route.sum() / count) if count else float("nan")
        ),
    }


class ScalarRouter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            current = width
        layers.append(nn.Linear(current, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.network(features))


class DirectStackingControl(nn.Module):
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current, width),
                    nn.LayerNorm(width),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            current = width
        layers.append(nn.Linear(current, n_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


@dataclass(frozen=True)
class RouterConfig:
    name: str
    model_type: str = "router"
    hidden_dims: tuple[int, ...] = (128, 64)
    network_dropout: float = 0.15
    expert_dropout: float = 0.0
    high_confidence_penalty: float = 0.0
    high_confidence_threshold: float = 0.9
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 8192
    max_epochs: int = 80
    patience: int = 12
    seed: int = 42


@dataclass
class TrainingResult:
    config: RouterConfig
    state_dict: dict[str, torch.Tensor]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    history: pd.DataFrame
    best_epoch: int
    best_macro_f1: float
    input_columns: list[str]

    def metadata(self) -> dict[str, Any]:
        output = asdict(self.config)
        output.update(
            {
                "best_epoch": self.best_epoch,
                "best_macro_f1": self.best_macro_f1,
                "input_columns": self.input_columns,
            }
        )
        return output


def _build_model(
    config: RouterConfig,
    input_dim: int,
    n_classes: int,
) -> nn.Module:
    if config.model_type == "router":
        return ScalarRouter(
            input_dim,
            hidden_dims=config.hidden_dims,
            dropout=config.network_dropout,
        )
    if config.model_type == "direct":
        return DirectStackingControl(
            input_dim,
            n_classes,
            hidden_dims=config.hidden_dims,
            dropout=config.network_dropout,
        )
    raise ValueError(f"Unknown model_type: {config.model_type}")


def _model_probabilities(
    model: nn.Module,
    model_type: str,
    features: torch.Tensor,
    sentinel_probs: torch.Tensor,
    alpha_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if model_type == "router":
        gate = model(features)
        return torch_mix_probabilities(
            sentinel_probs, alpha_probs, gate
        ), gate
    logits = model(features)
    probs = torch.softmax(logits, dim=1)
    return probs, torch.full(
        (len(features), 1),
        float("nan"),
        device=features.device,
    )


def predict_model(
    result: TrainingResult,
    features: pd.DataFrame,
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    device: str | torch.device,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device(device)
    values = features[result.input_columns].to_numpy(dtype=np.float32)
    scale = np.where(result.scaler_scale == 0, 1.0, result.scaler_scale)
    values = ((values - result.scaler_mean) / scale).astype(np.float32)
    sentinel = normalize_probabilities(sentinel_probs).astype(np.float32)
    alpha = normalize_probabilities(alpha_probs).astype(np.float32)
    model = _build_model(
        result.config,
        values.shape[1],
        sentinel.shape[1],
    ).to(device)
    model.load_state_dict(result.state_dict)
    model.eval()
    dataset = TensorDataset(
        torch.from_numpy(values),
        torch.from_numpy(sentinel),
        torch.from_numpy(alpha),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size or result.config.batch_size,
        shuffle=False,
    )
    probabilities = []
    gates = []
    with torch.no_grad():
        for feature_batch, sentinel_batch, alpha_batch in loader:
            feature_batch = feature_batch.to(device)
            sentinel_batch = sentinel_batch.to(device)
            alpha_batch = alpha_batch.to(device)
            probs, gate = _model_probabilities(
                model,
                result.config.model_type,
                feature_batch,
                sentinel_batch,
                alpha_batch,
            )
            probabilities.append(probs.cpu().numpy())
            gates.append(gate.cpu().numpy())
    return np.vstack(probabilities), np.vstack(gates).reshape(-1)


def train_model(
    config: RouterConfig,
    train_features: pd.DataFrame,
    train_sentinel_probs: np.ndarray,
    train_alpha_probs: np.ndarray,
    train_y: np.ndarray,
    validation_features: pd.DataFrame,
    validation_sentinel_probs: np.ndarray,
    validation_alpha_probs: np.ndarray,
    validation_y: np.ndarray,
    device: str | torch.device,
) -> TrainingResult:
    seed_everything(config.seed)
    device = torch.device(device)
    input_columns = list(train_features.columns)
    scaler = StandardScaler()
    train_values = scaler.fit_transform(
        train_features[input_columns]
    ).astype(np.float32)
    validation_values = scaler.transform(
        validation_features[input_columns]
    ).astype(np.float32)

    train_sentinel = normalize_probabilities(
        train_sentinel_probs
    ).astype(np.float32)
    train_alpha = normalize_probabilities(
        train_alpha_probs
    ).astype(np.float32)
    validation_sentinel = normalize_probabilities(
        validation_sentinel_probs
    ).astype(np.float32)
    validation_alpha = normalize_probabilities(
        validation_alpha_probs
    ).astype(np.float32)

    dataset = TensorDataset(
        torch.from_numpy(train_values),
        torch.from_numpy(train_sentinel),
        torch.from_numpy(train_alpha),
        torch.from_numpy(np.asarray(train_y, dtype=np.int64)),
    )
    loader_generator = torch.Generator().manual_seed(config.seed)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=loader_generator,
        pin_memory=device.type == "cuda",
    )
    model = _build_model(
        config,
        train_values.shape[1],
        train_sentinel.shape[1],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=max(2, config.patience // 3),
        min_lr=1e-6,
    )
    validation_feature_tensor = torch.from_numpy(
        validation_values
    ).to(device)
    validation_sentinel_tensor = torch.from_numpy(
        validation_sentinel
    ).to(device)
    validation_alpha_tensor = torch.from_numpy(
        validation_alpha
    ).to(device)

    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 0
    wait = 0
    history_rows = []
    dropout_generator = torch.Generator(device=device).manual_seed(
        config.seed + 100
    )
    dropout_groups = feature_dropout_groups(input_columns)

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        losses = []
        mean_gates = []
        for features_batch, sentinel_batch, alpha_batch, y_batch in loader:
            features_batch = features_batch.to(device, non_blocking=True)
            sentinel_batch = sentinel_batch.to(device, non_blocking=True)
            alpha_batch = alpha_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if config.model_type == "router":
                sentinel_mask, alpha_mask = apply_expert_dropout(
                    len(features_batch),
                    config.expert_dropout,
                    device,
                    dropout_generator,
                )
                routed_features = apply_feature_expert_dropout(
                    features_batch,
                    sentinel_mask,
                    alpha_mask,
                    dropout_groups,
                )
                gate = model(routed_features)
                probs = torch_mix_probabilities(
                    sentinel_batch,
                    alpha_batch,
                    gate,
                    sentinel_mask,
                    alpha_mask,
                )
                loss = nn.functional.nll_loss(
                    torch.log(probs.clamp_min(EPS)),
                    y_batch,
                )
                if config.high_confidence_penalty > 0:
                    sent_confidence = sentinel_batch.max(
                        dim=1, keepdim=True
                    ).values
                    high_confidence = torch.relu(
                        (
                            sent_confidence
                            - config.high_confidence_threshold
                        )
                        / max(
                            EPS,
                            1.0 - config.high_confidence_threshold,
                        )
                    )
                    loss = loss + config.high_confidence_penalty * (
                        gate * high_confidence
                    ).mean()
                mean_gates.append(float(gate.detach().mean().cpu()))
            else:
                logits = model(features_batch)
                loss = nn.functional.cross_entropy(logits, y_batch)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            validation_probs_tensor, validation_gate_tensor = (
                _model_probabilities(
                    model,
                    config.model_type,
                    validation_feature_tensor,
                    validation_sentinel_tensor,
                    validation_alpha_tensor,
                )
            )
        validation_probs = validation_probs_tensor.cpu().numpy()
        validation_score = f1_score(
            validation_y,
            validation_probs.argmax(axis=1),
            average="macro",
        )
        scheduler.step(validation_score)
        improved = validation_score > best_score + 1e-6
        if improved:
            best_score = float(validation_score)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
        history_rows.append(
            {
                "candidate": config.name,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_macro_f1": float(validation_score),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "mean_train_alpha_gate": (
                    float(np.mean(mean_gates))
                    if mean_gates
                    else float("nan")
                ),
                "mean_val_alpha_gate": (
                    float(
                        np.nanmean(
                            validation_gate_tensor.cpu().numpy()
                        )
                    )
                    if config.model_type == "router"
                    else float("nan")
                ),
                "is_best": improved,
            }
        )
        if epoch == 1 or epoch % 5 == 0 or improved:
            gate_text = (
                f"{float(np.nanmean(validation_gate_tensor.cpu().numpy())):.3f}"
                if config.model_type == "router"
                else "n/a"
            )
            marker = "  BEST" if improved else ""
            print(
                f"  Ep {epoch:03d}/{config.max_epochs} | "
                f"loss={np.mean(losses):.5f} | "
                f"meta_select Macro-F1={validation_score:.5f} | "
                f"mean w_alpha={gate_text} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}{marker}"
            )
        if wait >= config.patience:
            print(
                f"  Early stopping after {epoch} epochs; "
                f"best epoch={best_epoch}, Macro-F1={best_score:.5f}"
            )
            break

    return TrainingResult(
        config=config,
        state_dict=best_state,
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float32),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float32),
        history=pd.DataFrame(history_rows),
        best_epoch=best_epoch,
        best_macro_f1=best_score,
        input_columns=input_columns,
    )


def fit_fixed_epochs(
    config: RouterConfig,
    features: pd.DataFrame,
    sentinel_probs: np.ndarray,
    alpha_probs: np.ndarray,
    y_true: np.ndarray,
    epochs: int,
    device: str | torch.device,
) -> TrainingResult:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    seed_everything(config.seed)
    device = torch.device(device)
    input_columns = list(features.columns)
    scaler = StandardScaler()
    values = scaler.fit_transform(features[input_columns]).astype(np.float32)
    sentinel = normalize_probabilities(sentinel_probs).astype(np.float32)
    alpha = normalize_probabilities(alpha_probs).astype(np.float32)
    labels = np.asarray(y_true, dtype=np.int64)

    dataset = TensorDataset(
        torch.from_numpy(values),
        torch.from_numpy(sentinel),
        torch.from_numpy(alpha),
        torch.from_numpy(labels),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
        pin_memory=device.type == "cuda",
    )
    model = _build_model(
        config,
        values.shape[1],
        sentinel.shape[1],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=1e-6,
    )
    dropout_generator = torch.Generator(device=device).manual_seed(
        config.seed + 100
    )
    dropout_groups = feature_dropout_groups(input_columns)
    history_rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        mean_gates = []
        for features_batch, sentinel_batch, alpha_batch, y_batch in loader:
            features_batch = features_batch.to(device, non_blocking=True)
            sentinel_batch = sentinel_batch.to(device, non_blocking=True)
            alpha_batch = alpha_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if config.model_type == "router":
                sentinel_mask, alpha_mask = apply_expert_dropout(
                    len(features_batch),
                    config.expert_dropout,
                    device,
                    dropout_generator,
                )
                routed_features = apply_feature_expert_dropout(
                    features_batch,
                    sentinel_mask,
                    alpha_mask,
                    dropout_groups,
                )
                gate = model(routed_features)
                probs = torch_mix_probabilities(
                    sentinel_batch,
                    alpha_batch,
                    gate,
                    sentinel_mask,
                    alpha_mask,
                )
                loss = nn.functional.nll_loss(
                    torch.log(probs.clamp_min(EPS)),
                    y_batch,
                )
                if config.high_confidence_penalty > 0:
                    sent_confidence = sentinel_batch.max(
                        dim=1, keepdim=True
                    ).values
                    high_confidence = torch.relu(
                        (
                            sent_confidence
                            - config.high_confidence_threshold
                        )
                        / max(
                            EPS,
                            1.0 - config.high_confidence_threshold,
                        )
                    )
                    loss = loss + config.high_confidence_penalty * (
                        gate * high_confidence
                    ).mean()
                mean_gates.append(float(gate.detach().mean().cpu()))
            else:
                logits = model(features_batch)
                loss = nn.functional.cross_entropy(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        history_rows.append(
            {
                "candidate": config.name,
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "val_macro_f1": float("nan"),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "mean_train_alpha_gate": (
                    float(np.mean(mean_gates))
                    if mean_gates
                    else float("nan")
                ),
                "mean_val_alpha_gate": float("nan"),
                "is_best": epoch == epochs,
            }
        )
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            gate_text = (
                f"{float(np.mean(mean_gates)):.3f}"
                if mean_gates
                else "n/a"
            )
            print(
                f"  Full-val ep {epoch:03d}/{epochs} | "
                f"loss={np.mean(losses):.5f} | "
                f"mean w_alpha={gate_text} | "
                f"lr={optimizer.param_groups[0]['lr']:.2e}"
            )
    return TrainingResult(
        config=config,
        state_dict=copy.deepcopy(model.state_dict()),
        scaler_mean=np.asarray(scaler.mean_, dtype=np.float32),
        scaler_scale=np.asarray(scaler.scale_, dtype=np.float32),
        history=pd.DataFrame(history_rows),
        best_epoch=epochs,
        best_macro_f1=float("nan"),
        input_columns=input_columns,
    )
