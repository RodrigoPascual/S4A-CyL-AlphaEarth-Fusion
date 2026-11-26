"""Utilities for physical-parcel-disjoint controls.

The module deliberately lives beside the notebook so the complete experiment can
be copied to the GPU server as one folder.  It never writes into the canonical ``data`` or
``output`` trees; every generated object is stored below ``artifacts``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


SEED = 42
SCENARIOS = {
    "S1_Regional": "Escenario_1_Regional",
    "S2_Spatial": "Escenario_2_Spatial",
    "S3_Temporal": "Escenario_3_Temporal",
}
SPLITS = ("train", "val", "test")
CLASS_IDS = (110, 150, 438, 120, 170, 160, 330, 770, 435, 510)
CLASS_NAMES = {
    110: "Wheat",
    150: "Barley",
    438: "Sunflower",
    120: "Maize",
    170: "Oats",
    160: "Rye",
    330: "Grapes",
    770: "Peas",
    435: "Rapeseed",
    510: "Potatoes",
}
PERMANENT_CLASS_IDS = frozenset({330})
ANNUAL_CLASS_IDS = frozenset(set(CLASS_IDS) - set(PERMANENT_CLASS_IDS))


class IntegrityError(RuntimeError):
    """Raised when a scientific invariant is violated."""


class ExperimentConfig:
    """Portable experiment configuration resolved from the notebook location."""

    def __init__(
        self,
        project_root: Path,
        notebook_dir: Path,
        data_version: str = "02_processed_v3_clean_taxonomy",
        seed: int = SEED,
        mode: str = "FULL",
        n_bootstrap: int = 500,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.notebook_dir = Path(notebook_dir).resolve()
        self.data_version = data_version
        self.seed = int(seed)
        self.mode = str(mode).upper()
        self.n_bootstrap = int(n_bootstrap)
        self.data_root = self.project_root / "data" / data_version
        self.raw_data_root = self.project_root / "data" / "01_raw_samples_combined"
        self.canonical_output_root = self.project_root / "output" / "experiments"
        self.scripts_root = self.project_root / "scripts"
        self.artifact_root = self.notebook_dir / "artifacts"
        self.figure_root = self.artifact_root / "figures"
        self.table_root = self.artifact_root / "tables"
        self.manifest_root = self.artifact_root / "manifests"
        self.model_root = self.artifact_root / "models"
        self.prediction_root = self.artifact_root / "predictions"
        self.checkpoint_root = self.artifact_root / "checkpoints"
        self.log_root = self.artifact_root / "logs"

    @classmethod
    def from_notebook_dir(cls, notebook_dir: Path, **kwargs: Any) -> "ExperimentConfig":
        notebook_dir = Path(notebook_dir).resolve()
        return cls(find_project_root(notebook_dir), notebook_dir, **kwargs)

    def ensure_artifact_dirs(self) -> None:
        for path in (
            self.artifact_root,
            self.figure_root,
            self.table_root,
            self.manifest_root,
            self.model_root,
            self.prediction_root,
            self.checkpoint_root,
            self.log_root,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def scenario_dir(self, scenario: str, raw: bool = False) -> Path:
        if scenario not in SCENARIOS:
            raise KeyError(f"Unknown scenario: {scenario}")
        return (self.raw_data_root if raw else self.data_root) / SCENARIOS[scenario]

    def split_path(self, scenario: str, split: str, raw: bool = False) -> Path:
        if split not in SPLITS:
            raise KeyError(f"Unknown split: {split}")
        suffix = "fused.csv.gz" if raw else "fused_clean.csv.gz"
        return self.scenario_dir(scenario, raw=raw) / f"{split}_{suffix}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "project_root": str(self.project_root),
            "notebook_dir": str(self.notebook_dir),
            "data_version": self.data_version,
            "data_root": str(self.data_root),
            "raw_data_root": str(self.raw_data_root),
            "artifact_root": str(self.artifact_root),
            "seed": self.seed,
            "mode": self.mode,
            "n_bootstrap": self.n_bootstrap,
        }


def find_project_root(start: Path | str) -> Path:
    """Find the project root without assuming a Windows or the GPU server absolute path."""

    current = Path(start).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "data").is_dir() and (candidate / "scripts").is_dir():
            return candidate
    raise FileNotFoundError(
        f"Could not find a project root containing data/ and scripts/ above {current}"
    )


def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def environment_snapshot() -> dict[str, Any]:
    packages: dict[str, str] = {}
    for name in ("numpy", "pandas", "polars", "sklearn", "torch", "matplotlib"):
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            packages[name] = "not-installed"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
    }


def validate_runtime_dependencies(mode: str = "FULL") -> pd.DataFrame:
    import importlib.util

    modules = (
        "numpy",
        "pandas",
        "matplotlib",
        "sklearn",
        "polars",
        "torch",
        "catboost",
        "tabm",
        "rtdl_num_embeddings",
    )
    rows = [{"module": name, "available": importlib.util.find_spec(name) is not None} for name in modules]
    frame = pd.DataFrame(rows)
    missing = frame.loc[~frame["available"], "module"].tolist()
    if str(mode).upper() == "FULL" and missing:
        raise RuntimeError(
            "FULL mode requires the E05/E07 environment. Missing modules: " + ", ".join(missing)
        )
    return frame


def save_json(payload: Mapping[str, Any], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set | frozenset):
        return sorted(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def checkpoint_complete(path: Path, required_keys: Sequence[str] = ()) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return payload.get("status") == "complete" and all(key in payload for key in required_keys)


def mark_checkpoint(path: Path, section: str, **details: Any) -> None:
    save_json(
        {
            "status": "complete",
            "section": section,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **details,
        },
        path,
    )


class CheckpointStore:
    """Atomic phase receipts invalidated by any configuration-hash change."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, phase: str) -> Path:
        safe_phase = phase.replace("/", "_").replace("\\", "_")
        return self.root / f"{safe_phase}.json"

    def is_complete(self, phase: str, config_hash: str) -> bool:
        path = self._path(phase)
        if not path.is_file():
            return False
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            payload.get("status") == "complete"
            and payload.get("config_hash") == config_hash
            and all(Path(output).exists() for output in payload.get("required_outputs", []))
        )

    def load(self, phase: str) -> dict[str, Any]:
        return json.loads(self._path(phase).read_text(encoding="utf-8"))

    def complete(
        self,
        phase: str,
        config_hash: str,
        outputs: Mapping[str, Any],
        required_outputs: Sequence[Path] = (),
    ) -> None:
        payload = {
            "phase": phase,
            "status": "complete",
            "config_hash": config_hash,
            "outputs": dict(outputs),
            "required_outputs": [str(Path(path).resolve()) for path in required_outputs],
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        final_path = self._path(phase)
        temporary = final_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default),
            encoding="utf-8",
        )
        temporary.replace(final_path)


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def configuration_hash(config: ExperimentConfig, phase: str, **parameters: Any) -> str:
    return sha256_text(canonical_json({"config": config.as_dict(), "phase": phase, "parameters": parameters}))


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return metadata with a stable target name while preserving all features."""

    result = frame.copy()
    if "crop_id" not in result.columns:
        for candidate in (
            "label_original_meta_sent",
            "label",
            "true_label",
            "label_original_meta_alph",
        ):
            if candidate in result.columns:
                result["crop_id"] = result[candidate]
                break
    required = {"parcel_id", "year", "crop_id"}
    missing = required - set(result.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    result["parcel_id"] = result["parcel_id"].astype(str)
    result["year"] = pd.to_numeric(result["year"], errors="raise").astype(int)
    result["crop_id"] = pd.to_numeric(result["crop_id"], errors="raise").astype(int)
    return result


def assert_unique_parcel_year(
    frame: pd.DataFrame,
    parcel_col: str = "parcel_id",
    year_col: str = "year",
) -> None:
    missing = {parcel_col, year_col} - set(frame.columns)
    if missing:
        raise KeyError(f"Missing identity columns: {sorted(missing)}")
    duplicated = frame.duplicated([parcel_col, year_col], keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, [parcel_col, year_col]].head(10).to_dict("records")
        raise IntegrityError(
            f"Expected one record per parcel_id + year; found {int(duplicated.sum())} "
            f"duplicated rows. Examples={examples}"
        )


def read_csv_columns(path: Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Read selected columns, tolerating historical files mislabeled as .gz."""

    path = Path(path)
    kwargs: dict[str, Any] = {"usecols": list(columns) if columns else None}
    try:
        return pd.read_csv(path, **kwargs)
    except (OSError, EOFError):
        raise
    except Exception as first_error:
        try:
            return pd.read_csv(path, compression=None, **kwargs)
        except Exception:
            raise first_error


def load_split_metadata(path: Path, split: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, compression="infer").columns.tolist()
    desired = [
        name
        for name in (
            "parcel_id",
            "year",
            "label",
            "crop_id",
            "tile_id_meta_sent",
            "patch_name_meta_sent",
            "source_tile_ids_meta_recon",
            "total_pixels_reconstructed_meta_recon",
            "dominant_pixel_share_meta_recon",
        )
        if name in header
    ]
    frame = canonicalize_columns(read_csv_columns(path, desired))
    frame["split"] = split
    frame["source_row"] = np.arange(len(frame), dtype=np.int64)
    return frame


def split_overlap_audit(
    frame: pd.DataFrame,
    split_col: str = "split",
    parcel_col: str = "parcel_id",
    year_col: str = "year",
) -> pd.DataFrame:
    """Quantify overlap at physical-parcel and parcel-year grains."""

    required = {split_col, parcel_col, year_col}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")
    rows: list[dict[str, Any]] = []
    split_values = [value for value in SPLITS if value in set(frame[split_col])]
    split_values += sorted(set(frame[split_col]) - set(split_values))
    for split_a, split_b in combinations(split_values, 2):
        a = frame.loc[frame[split_col] == split_a]
        b = frame.loc[frame[split_col] == split_b]
        ids_a = set(a[parcel_col].astype(str))
        ids_b = set(b[parcel_col].astype(str))
        records_a = set(zip(a[parcel_col].astype(str), a[year_col].astype(int)))
        records_b = set(zip(b[parcel_col].astype(str), b[year_col].astype(int)))
        parcel_overlap = len(ids_a & ids_b)
        record_overlap = len(records_a & records_b)
        rows.append(
            {
                "split_a": split_a,
                "split_b": split_b,
                "parcels_a": len(ids_a),
                "parcels_b": len(ids_b),
                "parcel_overlap": parcel_overlap,
                "parcel_overlap_pct_of_a": 100 * parcel_overlap / max(len(ids_a), 1),
                "parcel_overlap_pct_of_b": 100 * parcel_overlap / max(len(ids_b), 1),
                "parcel_year_overlap": record_overlap,
            }
        )
    return pd.DataFrame(rows)


def assert_parcel_disjoint(
    manifest: pd.DataFrame,
    parcel_col: str = "parcel_id",
    split_col: str = "split",
) -> None:
    required = {parcel_col, split_col}
    missing = required - set(manifest.columns)
    if missing:
        raise KeyError(f"Missing manifest columns: {sorted(missing)}")
    counts = manifest.groupby(parcel_col, dropna=False)[split_col].nunique()
    offenders = counts[counts > 1]
    if not offenders.empty:
        sample = offenders.index.astype(str).tolist()[:10]
        raise ValueError(
            f"Physical parcel leakage: {len(offenders)} parcel_id values occur in "
            f"multiple splits; examples={sample}"
        )


def _parcel_strata(frame: pd.DataFrame) -> pd.DataFrame:
    frame = canonicalize_columns(frame)
    counts = (
        frame.groupby(["parcel_id", "crop_id"], observed=True)
        .size()
        .rename("n")
        .reset_index()
    )
    counts = counts.sort_values(["parcel_id", "n", "crop_id"], ascending=[True, False, True])
    dominant = counts.drop_duplicates("parcel_id", keep="first")
    years = frame.groupby("parcel_id", observed=True)["year"].agg(["min", "max", "nunique"])
    return dominant.merge(years, on="parcel_id", how="left")


def group_partition(
    frame: pd.DataFrame,
    fractions: Sequence[float] = (0.6, 0.2, 0.2),
    seed: int = SEED,
    split_names: Sequence[str] = SPLITS,
) -> pd.DataFrame:
    """Stratified group partition: every parcel is assigned exactly once.

    Stratification operates on each parcel's dominant crop label.  Within every
    crop stratum, parcels are deterministically shuffled and assigned using the
    requested proportions.  All yearly records then inherit the parcel split.
    """

    if len(fractions) != len(split_names):
        raise ValueError("fractions and split_names must have equal length")
    fractions_array = np.asarray(fractions, dtype=float)
    if np.any(fractions_array <= 0) or not np.isclose(fractions_array.sum(), 1.0):
        raise ValueError("fractions must be positive and sum to one")
    base = canonicalize_columns(frame).reset_index(drop=True)
    result = base.copy()
    inverse = np.rint(1.0 / fractions_array).astype(int)
    common_splits = int(round(1.0 / fractions_array.min()))
    fold_counts = np.rint(fractions_array * common_splits).astype(int)
    can_use_folds = (
        fold_counts.sum() == common_splits
        and np.allclose(fold_counts / common_splits, fractions_array)
        and base["parcel_id"].nunique() >= common_splits
    )
    used_group_folds = False
    if can_use_folds:
        try:
            from sklearn.model_selection import StratifiedGroupKFold

            fold_by_row = np.full(len(base), -1, dtype=int)
            splitter = StratifiedGroupKFold(
                n_splits=common_splits, shuffle=True, random_state=seed
            )
            dummy = np.zeros((len(base), 1), dtype=np.int8)
            for fold, (_, fold_indices) in enumerate(
                splitter.split(dummy, base["crop_id"].to_numpy(), groups=base["parcel_id"].to_numpy())
            ):
                fold_by_row[fold_indices] = fold
            if np.any(fold_by_row < 0):
                raise RuntimeError("Grouped folds did not assign every row")
            fold_to_split = {}
            start = 0
            for split_name, count in zip(split_names, fold_counts):
                for fold in range(start, start + int(count)):
                    fold_to_split[fold] = split_name
                start += int(count)
            result["split"] = pd.Series(fold_by_row).map(fold_to_split).to_numpy()
            used_group_folds = True
        except (ImportError, ValueError):
            used_group_folds = False
    if not used_group_folds:
        parcels = _parcel_strata(base)
        rng = np.random.default_rng(seed)
        assignments: dict[str, str] = {}
        cumulative = np.cumsum(fractions_array)
        for _, stratum in parcels.groupby("crop_id", sort=True, observed=True):
            ids = stratum["parcel_id"].astype(str).to_numpy(copy=True)
            rng.shuffle(ids)
            boundaries = np.rint(cumulative[:-1] * len(ids)).astype(int)
            for split_name, group_ids in zip(split_names, np.split(ids, boundaries)):
                assignments.update({parcel_id: split_name for parcel_id in group_ids})
        result["split"] = result["parcel_id"].map(assignments)
    if result["split"].isna().any():
        raise RuntimeError("Some parcels were not assigned to a split")
    assert_parcel_disjoint(result)
    return result


def partition_with_fixed_test(
    development: pd.DataFrame,
    fixed_test: pd.DataFrame,
    seed: int = SEED,
    train_fraction_within_dev: float = 0.75,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Keep test fixed, purge recurring IDs from development, split dev by parcel."""

    if not 0 < train_fraction_within_dev < 1:
        raise ValueError("train_fraction_within_dev must be between zero and one")
    dev = canonicalize_columns(development).reset_index(drop=True)
    test = canonicalize_columns(fixed_test).reset_index(drop=True)
    test_ids = set(test["parcel_id"])
    purge_mask = dev["parcel_id"].isin(test_ids)
    purged = dev.loc[purge_mask]
    retained = dev.loc[~purge_mask].copy()
    dev_manifest = group_partition(
        retained,
        fractions=(train_fraction_within_dev, 1 - train_fraction_within_dev),
        seed=seed,
        split_names=("train", "val"),
    )
    test_manifest = test.copy()
    test_manifest["split"] = "test"
    manifest = pd.concat([dev_manifest, test_manifest], ignore_index=True)
    assert_parcel_disjoint(manifest)
    audit = {
        "original_development_rows": int(len(dev)),
        "retained_development_rows": int(len(retained)),
        "purged_development_rows": int(purge_mask.sum()),
        "purged_development_parcels": int(purged["parcel_id"].nunique()),
        "fixed_test_rows": int(len(test)),
        "fixed_test_parcels": int(test["parcel_id"].nunique()),
    }
    return manifest, audit


def assert_prediction_alignment(
    metadata: pd.DataFrame,
    predictions: pd.DataFrame,
    metadata_label_candidates: Sequence[str] = ("true_label", "crop_id", "label"),
    prediction_label_candidates: Sequence[str] = ("true_label", "y_true", "label"),
) -> None:
    if len(metadata) != len(predictions):
        raise ValueError(
            f"Prediction alignment failed: metadata has {len(metadata)} rows but "
            f"predictions has {len(predictions)}"
        )
    metadata_col = next((c for c in metadata_label_candidates if c in metadata.columns), None)
    prediction_col = next((c for c in prediction_label_candidates if c in predictions.columns), None)
    if metadata_col is None or prediction_col is None:
        raise KeyError("Could not identify true-label columns for alignment check")
    metadata_labels = pd.to_numeric(metadata[metadata_col], errors="raise").to_numpy()
    prediction_labels = pd.to_numeric(predictions[prediction_col], errors="raise").to_numpy()
    mismatch = np.flatnonzero(metadata_labels != prediction_labels)
    if mismatch.size:
        sample = mismatch[:10].tolist()
        raise ValueError(
            f"Prediction alignment failed: {mismatch.size} row-order label mismatches; "
            f"first positions={sample}"
        )


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[Any] | None = None) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    classes = np.asarray(list(labels) if labels is not None else np.unique(y_true))
    scores: list[float] = []
    for label in classes:
        tp = np.sum((y_true == label) & (y_pred == label))
        fp = np.sum((y_true != label) & (y_pred == label))
        fn = np.sum((y_true == label) & (y_pred != label))
        denominator = 2 * tp + fp + fn
        scores.append(float(2 * tp / denominator) if denominator else 0.0)
    return float(np.mean(scores))


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def _metric_value(metric: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if metric == "macro_f1":
        return macro_f1(y_true, y_pred)
    if metric == "accuracy":
        return accuracy(y_true, y_pred)
    raise KeyError(f"Unsupported metric: {metric}")


def paired_cluster_bootstrap(
    frame: pd.DataFrame,
    reference_col: str,
    candidate_col: str,
    metric: str = "macro_f1",
    cluster_col: str = "parcel_id",
    target_col: str = "y_true",
    n_bootstrap: int = 500,
    seed: int = SEED,
    confidence: float = 0.95,
    include_samples: bool = False,
) -> dict[str, Any]:
    """Paired bootstrap of candidate minus reference, resampling parcels."""

    required = {cluster_col, target_col, reference_col, candidate_col}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Missing bootstrap columns: {sorted(missing)}")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    data = frame.reset_index(drop=True)
    cluster_values = data[cluster_col].astype(str)
    positions = {
        str(cluster): np.asarray(indices, dtype=np.int64)
        for cluster, indices in cluster_values.groupby(cluster_values, sort=False).groups.items()
    }
    clusters = np.asarray(list(positions), dtype=object)
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        rows = np.concatenate([positions[cluster] for cluster in sampled])
        truth = data[target_col].to_numpy()[rows]
        reference = data[reference_col].to_numpy()[rows]
        candidate = data[candidate_col].to_numpy()[rows]
        deltas[index] = _metric_value(metric, truth, candidate) - _metric_value(
            metric, truth, reference
        )
    alpha = (1 - confidence) / 2
    estimate = _metric_value(
        metric, data[target_col].to_numpy(), data[candidate_col].to_numpy()
    ) - _metric_value(metric, data[target_col].to_numpy(), data[reference_col].to_numpy())
    result = {
        "metric": metric,
        "comparison": f"{candidate_col} - {reference_col}",
        "estimate": float(estimate),
        "ci_low": float(np.quantile(deltas, alpha)),
        "ci_high": float(np.quantile(deltas, 1 - alpha)),
        "probability_positive": float(np.mean(deltas > 0)),
        "n_clusters": int(len(clusters)),
        "n_rows": int(len(data)),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
    if include_samples:
        result["samples"] = deltas.tolist()
    return result


def dataframe_fingerprint(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    ordered = frame.loc[:, list(columns)].astype(str).sort_values(list(columns))
    payload = ordered.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def summarize_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    frame = canonicalize_columns(manifest)
    if "split" not in frame.columns:
        raise KeyError("Manifest must contain split")
    summary = (
        frame.groupby("split", observed=True)
        .agg(rows=("parcel_id", "size"), parcels=("parcel_id", "nunique"), years=("year", "nunique"))
        .reset_index()
    )
    summary["row_pct"] = 100 * summary["rows"] / summary["rows"].sum()
    summary["parcel_pct"] = 100 * summary["parcels"] / summary["parcels"].sum()
    return summary


def crop_group(crop_id: int) -> str:
    return "permanent" if int(crop_id) in PERMANENT_CLASS_IDS else "annual"


def label_persistence_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-crop probability that consecutive observations keep the label."""

    data = canonicalize_columns(frame).sort_values(["parcel_id", "year"])
    data["previous_crop_id"] = data.groupby("parcel_id", observed=True)["crop_id"].shift()
    data["previous_year"] = data.groupby("parcel_id", observed=True)["year"].shift()
    pairs = data.loc[data["previous_crop_id"].notna()].copy()
    pairs["same_label"] = pairs["crop_id"] == pairs["previous_crop_id"]
    pairs["year_gap"] = pairs["year"] - pairs["previous_year"]
    pairs = pairs.loc[pairs["year_gap"] == 1].copy()
    pairs["crop_group"] = pairs["crop_id"].map(crop_group)
    return (
        pairs.groupby(["crop_group", "crop_id"], observed=True)
        .agg(
            transitions=("same_label", "size"),
            persistence=("same_label", "mean"),
            mean_year_gap=("year_gap", "mean"),
        )
        .reset_index()
        .assign(crop_name=lambda value: value["crop_id"].map(CLASS_NAMES))
    )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    numerator = np.sum(a * b, axis=1)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def alphaearth_temporal_similarity(
    frame: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Cosine and Euclidean drift between consecutive annual AE embeddings."""

    data = canonicalize_columns(frame).sort_values(["parcel_id", "year"]).reset_index(drop=True)
    if feature_columns is None:
        feature_columns = [
            column
            for column in data.columns
            if column.startswith("A") and "_mean_vec_alph" in column
        ]
    if not feature_columns:
        raise ValueError("No AlphaEarth mean embedding columns were found")
    previous = data.groupby("parcel_id", observed=True)[list(feature_columns)].shift()
    valid = previous.notna().all(axis=1) & data[list(feature_columns)].notna().all(axis=1)
    current_values = data.loc[valid, list(feature_columns)].to_numpy(dtype=float)
    previous_values = previous.loc[valid, list(feature_columns)].to_numpy(dtype=float)
    result = data.loc[valid, ["parcel_id", "year", "crop_id"]].copy()
    result["previous_year"] = data.groupby("parcel_id", observed=True)["year"].shift().loc[valid].astype(int)
    result["year_gap"] = result["year"] - result["previous_year"]
    result["cosine_similarity"] = cosine_similarity(current_values, previous_values)
    result["euclidean_distance"] = np.linalg.norm(current_values - previous_values, axis=1)
    result["same_label"] = (
        data.loc[valid, "crop_id"].to_numpy()
        == data.groupby("parcel_id", observed=True)["crop_id"].shift().loc[valid].to_numpy()
    )
    result["crop_group"] = result["crop_id"].map(crop_group)
    return result.loc[result["year_gap"] == 1].reset_index(drop=True)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres between two WGS84 coordinates."""

    if lat1 == lat2 and lon1 == lon2:
        return 0.0
    radius_m = 6_371_008.8
    phi1, phi2 = np.radians([lat1, lat2])
    delta_phi = np.radians(lat2 - lat1)
    delta_lambda = np.radians(lon2 - lon1)
    value = (
        np.sin(delta_phi / 2) ** 2
        + np.cos(phi1) * np.cos(phi2) * np.sin(delta_lambda / 2) ** 2
    )
    return float(2 * radius_m * np.arctan2(np.sqrt(value), np.sqrt(1 - value)))


def adjacent_year_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.loc[:, ["parcel_id", "year"]].drop_duplicates().copy()
    data["parcel_id"] = data["parcel_id"].astype(str)
    data["year"] = pd.to_numeric(data["year"], errors="raise").astype(int)
    data = data.sort_values(["parcel_id", "year"])
    data["year_to"] = data.groupby("parcel_id", observed=True)["year"].shift(-1)
    result = data.loc[data["year_to"] == data["year"] + 1, ["parcel_id", "year"]].copy()
    result = result.rename(columns={"year": "year_from"})
    result["year_to"] = result["year_from"] + 1
    return result.reset_index(drop=True)


def load_control_split(
    source_paths: Mapping[str, Path],
    manifest: pd.DataFrame | Path,
    control_split: str,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Load only manifest-selected rows without materializing copied datasets."""

    manifest_frame = pd.read_csv(manifest) if isinstance(manifest, (str, Path)) else manifest.copy()
    required_manifest = {"source_split", "source_row", "parcel_id", "year", "crop_id", "split"}
    missing = required_manifest - set(manifest_frame.columns)
    if missing:
        raise KeyError(f"Missing manifest columns: {sorted(missing)}")
    selected = manifest_frame.loc[manifest_frame["split"] == control_split].copy()
    selected["_manifest_order"] = np.arange(len(selected), dtype=np.int64)
    selected["parcel_id"] = selected["parcel_id"].astype(str)
    pieces: list[pd.DataFrame] = []
    for source_split, requested in selected.groupby("source_split", sort=False, observed=True):
        if source_split not in source_paths:
            raise KeyError(f"No source path for split {source_split!r}")
        source_path = Path(source_paths[source_split])
        header = pd.read_csv(source_path, nrows=0).columns.tolist()
        label_col = next(
            (
                name
                for name in (
                    "label_original_meta_sent",
                    "label",
                    "crop_id",
                    "label_original_meta_alph",
                )
                if name in header
            ),
            None,
        )
        if label_col is None:
            raise IntegrityError(f"No target column in {source_path}")
        usecols = list(dict.fromkeys(["parcel_id", "year", label_col, *feature_columns]))
        absent = set(usecols) - set(header)
        if absent:
            raise IntegrityError(f"Missing columns in {source_path}: {sorted(absent)}")
        source = read_csv_columns(source_path, usecols).reset_index(drop=True)
        source["source_row"] = np.arange(len(source), dtype=np.int64)
        requested_columns = [
            "source_row",
            "parcel_id",
            "year",
            "crop_id",
            "_manifest_order",
        ]
        joined = requested[requested_columns].merge(
            source,
            on="source_row",
            how="left",
            suffixes=("_manifest", "_source"),
            validate="one_to_one",
        )
        source_parcel = joined["parcel_id_source"].astype(str)
        manifest_parcel = joined["parcel_id_manifest"].astype(str)
        source_year = pd.to_numeric(joined["year_source"], errors="raise").astype(int)
        manifest_year = pd.to_numeric(joined["year_manifest"], errors="raise").astype(int)
        source_label = pd.to_numeric(joined[label_col], errors="raise").astype(int)
        manifest_label = pd.to_numeric(joined["crop_id"], errors="raise").astype(int)
        if not (
            source_parcel.equals(manifest_parcel)
            and source_year.equals(manifest_year)
            and source_label.equals(manifest_label)
        ):
            raise IntegrityError(
                f"Manifest/source identity mismatch for {source_split}; source files may have changed"
            )
        output = pd.DataFrame(
            {
                "parcel_id": manifest_parcel,
                "year": manifest_year,
                "crop_id": manifest_label,
                "source_split": source_split,
                "source_row": joined["source_row"].astype(np.int64),
                "_manifest_order": joined["_manifest_order"].astype(np.int64),
            }
        )
        for column in feature_columns:
            output[column] = joined[column].to_numpy()
        pieces.append(output)
    if not pieces:
        return pd.DataFrame(columns=["parcel_id", "year", "crop_id", *feature_columns])
    result = pd.concat(pieces, ignore_index=True).sort_values("_manifest_order")
    return result.drop(columns="_manifest_order").reset_index(drop=True)


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise IntegrityError("Probabilities must be a finite two-dimensional matrix")
    values = np.clip(values, 0.0, None)
    totals = values.sum(axis=1, keepdims=True)
    if np.any(totals <= 0):
        raise IntegrityError("Every probability row must have positive mass")
    return values / totals


def select_late_weight(
    sentinel_validation: np.ndarray,
    alphaearth_validation: np.ndarray,
    y_validation: Sequence[int],
    grid: Iterable[float] | None = None,
) -> tuple[float, pd.DataFrame]:
    """Choose one global Sentinel weight exclusively from validation labels."""

    sentinel = normalize_probabilities(sentinel_validation)
    alphaearth = normalize_probabilities(alphaearth_validation)
    if sentinel.shape != alphaearth.shape:
        raise ValueError("Expert probability matrices must have equal shape")
    truth = np.asarray(y_validation)
    if len(truth) != len(sentinel):
        raise ValueError("Validation labels and probabilities have different lengths")
    weights = np.asarray(list(grid) if grid is not None else np.arange(0.0, 1.001, 0.01))
    rows = []
    for weight in weights:
        if not 0 <= weight <= 1:
            raise ValueError("Late-fusion weights must lie in [0, 1]")
        mixed = weight * sentinel + (1 - weight) * alphaearth
        rows.append(
            {
                "sentinel_weight": float(weight),
                "alphaearth_weight": float(1 - weight),
                "validation_macro_f1": macro_f1(truth, mixed.argmax(axis=1)),
            }
        )
    curve = pd.DataFrame(rows)
    best_score = curve["validation_macro_f1"].max()
    best = curve.loc[np.isclose(curve["validation_macro_f1"], best_score)].copy()
    # Deterministic conservative tie-break: closest to equal weighting, then larger Sentinel weight.
    best["distance_to_half"] = (best["sentinel_weight"] - 0.5).abs()
    best = best.sort_values(["distance_to_half", "sentinel_weight"], ascending=[True, False])
    return float(best.iloc[0]["sentinel_weight"]), curve


def evaluate_decision_rules(
    disjoint_delta: float,
    disjoint_ci: tuple[float, float],
    current_delta: float,
    grapes_delta: float,
    annual_delta: float,
    matched_delta: float,
    tolerance: float = 0.003,
) -> dict[str, Any]:
    """Apply only the conclusion branches declared before observing results."""

    ci_low, ci_high = disjoint_ci
    attenuation = current_delta - disjoint_delta
    flags = {
        "robust_complementarity": bool(disjoint_delta > 0 and ci_low > 0),
        "attenuated_but_retained": bool(disjoint_delta > 0 and attenuation > tolerance),
        "grape_specific_attenuation": bool(grapes_delta <= tolerance and annual_delta > tolerance),
        "sample_size_explanation": bool(abs(disjoint_delta - matched_delta) <= tolerance),
        "leakage_sensitive": bool(
            disjoint_delta <= tolerance and matched_delta > disjoint_delta + tolerance
        ),
    }
    sentences = []
    if flags["robust_complementarity"]:
        sentences.append(
            "The parcel-disjoint control supports robust out-of-parcel complementarity: "
            "the paired 95% interval for the fusion gain excludes zero."
        )
    elif disjoint_delta > 0:
        sentences.append(
            "The gain remains positive after parcel disjointness, but its interval includes zero; "
            "the evidence is compatible with retained but uncertain complementarity."
        )
    else:
        sentences.append(
            "The gain does not remain positive after parcel disjointness; the central fusion claim "
            "must be weakened for out-of-parcel generalization."
        )
    if flags["attenuated_but_retained"]:
        sentences.append(
            "The retained gain is materially smaller than the current estimate; this is reported as "
            "attenuation, without attributing all of it to leakage."
        )
    if flags["grape_specific_attenuation"]:
        sentences.append(
            "The grapes gain collapses while the annual-crop gain remains positive, so the "
            "grape-specific structural interpretation must be weakened."
        )
    if flags["sample_size_explanation"]:
        sentences.append(
            "The size-matched leaky comparator is similar to the disjoint control, indicating that "
            "reduced development-set size can explain much of the change."
        )
    if flags["leakage_sensitive"]:
        sentences.append(
            "The contrast with the size-matched comparator is leakage-sensitive and requires "
            "revision of the main claim."
        )
    return {
        "flags": flags,
        "inputs": {
            "disjoint_delta": float(disjoint_delta),
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "current_delta": float(current_delta),
            "grapes_delta": float(grapes_delta),
            "annual_delta": float(annual_delta),
            "matched_delta": float(matched_delta),
            "tolerance": float(tolerance),
        },
        "interpretation": " ".join(sentences),
        "claims_not_supported": [
            "A causal effect of leakage on performance.",
            "That numeric parcel_id overlap alone proves physical identity.",
            "That grapes represent all permanent crops.",
            "That one random seed characterizes training variability.",
        ],
    }


def probability_columns(frame: pd.DataFrame) -> list[str]:
    candidates = [
        column
        for column in frame.columns
        if column.startswith(("prob_", "p_", "class_")) and pd.api.types.is_numeric_dtype(frame[column])
    ]
    if candidates:
        return candidates
    excluded = {"true_label", "y_true", "label", "crop_id", "parcel_id", "year"}
    numeric = [
        column
        for column in frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(frame[column])
    ]
    return numeric


def predictions_to_labels(probabilities: pd.DataFrame | np.ndarray, class_ids: Sequence[int]) -> np.ndarray:
    values = probabilities.to_numpy() if isinstance(probabilities, pd.DataFrame) else np.asarray(probabilities)
    if values.ndim != 2 or values.shape[1] != len(class_ids):
        raise ValueError("Probability matrix width does not match class_ids")
    return np.asarray(class_ids)[np.argmax(values, axis=1)]


def per_crop_metrics(
    y_true: Sequence[int],
    predictions: Mapping[str, Sequence[int]],
    class_ids: Sequence[int] = CLASS_IDS,
) -> pd.DataFrame:
    truth = np.asarray(y_true)
    rows: list[dict[str, Any]] = []
    for crop_id in class_ids:
        crop_mask = truth == crop_id
        for model_name, model_predictions in predictions.items():
            pred = np.asarray(model_predictions)
            tp = np.sum(crop_mask & (pred == crop_id))
            fp = np.sum(~crop_mask & (pred == crop_id))
            fn = np.sum(crop_mask & (pred != crop_id))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append(
                {
                    "crop_id": crop_id,
                    "crop_name": CLASS_NAMES.get(crop_id, str(crop_id)),
                    "crop_group": crop_group(crop_id),
                    "model": model_name,
                    "support": int(crop_mask.sum()),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1),
                }
            )
    return pd.DataFrame(rows)


def seen_unseen_flags(test_metadata: pd.DataFrame, train_metadata: pd.DataFrame) -> pd.Series:
    train_ids = set(canonicalize_columns(train_metadata)["parcel_id"])
    test = canonicalize_columns(test_metadata)
    return test["parcel_id"].isin(train_ids).map({True: "seen", False: "unseen"})


def compact_display(frame: pd.DataFrame, rows: int = 12) -> pd.DataFrame:
    """Bound notebook output without altering the saved full table."""

    if len(frame) <= rows:
        return frame
    head = math.ceil(rows / 2)
    tail = rows - head
    return pd.concat([frame.head(head), frame.tail(tail)])


def scenario_source_paths(config: ExperimentConfig, scenario: str) -> dict[str, Path]:
    return {split: config.split_path(scenario, split) for split in SPLITS}


def _read_header(path: Path) -> list[str]:
    try:
        return pd.read_csv(path, nrows=0).columns.tolist()
    except Exception as first_error:
        try:
            return pd.read_csv(path, nrows=0, compression=None).columns.tolist()
        except Exception:
            raise first_error


def validate_inputs(config: ExperimentConfig, allow_smoke_fallback: bool = False) -> dict[str, Any]:
    """Validate all v3 inputs and freeze the paper taxonomy before expensive work."""

    requested_root = config.data_root
    execution_level = "FULL"
    if not requested_root.is_dir() and allow_smoke_fallback:
        fallback = config.project_root / "data" / "02_processed_v2"
        if fallback.is_dir():
            requested_root = fallback
            execution_level = "SMOKE_SCHEMA_ONLY"
    if not requested_root.is_dir():
        raise FileNotFoundError(
            f"Required clean v3 data not found at {config.data_root}. Run FULL on the GPU server; "
            "do not substitute v1/v2 for scientific results."
        )
    rows = []
    for scenario, directory in SCENARIOS.items():
        for split in SPLITS:
            path = requested_root / directory / f"{split}_fused_clean.csv.gz"
            if not path.is_file():
                raise FileNotFoundError(path)
            columns = _read_header(path)
            target = next(
                (name for name in ("label_original_meta_sent", "label", "crop_id") if name in columns),
                None,
            )
            required = {"parcel_id", "year"}
            if target is None or not required.issubset(columns):
                raise IntegrityError(f"Invalid schema for {path}")
            rows.append(
                {
                    "scenario": scenario,
                    "split": split,
                    "path": str(path.relative_to(config.project_root)),
                    "bytes": path.stat().st_size,
                    "columns": len(columns),
                    "target_column": target,
                    "has_alpha_mean": any("_mean_vec_alph" in c for c in columns),
                    "has_sentinel_mean_std": any("_mean_vec_sent" in c for c in columns)
                    and any("_std_vec_sent" in c for c in columns),
                }
            )
    class_map_path = (
        config.canonical_output_root
        / "E05_contextual_meta_learner_benchmark_clean_taxonomy"
        / "S3_Temporal"
        / "reports"
        / "class_index_mapping.csv"
    )
    if class_map_path.is_file():
        mapping = pd.read_csv(class_map_path).sort_values("class_index")
        observed = tuple(mapping["class_original"].astype(int))
        if observed != CLASS_IDS:
            raise IntegrityError(f"Frozen class order differs from E05: expected={CLASS_IDS}, observed={observed}")
    return {
        "execution_level": execution_level,
        "effective_data_root": str(requested_root),
        "inputs": pd.DataFrame(rows),
        "class_ids": CLASS_IDS,
        "class_names": [CLASS_NAMES[value] for value in CLASS_IDS],
    }


def load_scenario_metadata(
    config: ExperimentConfig,
    scenario: str,
    data_root: Path | None = None,
    row_limit: int | None = None,
) -> pd.DataFrame:
    root = Path(data_root) if data_root is not None else config.data_root
    pieces = []
    for split in SPLITS:
        path = root / SCENARIOS[scenario] / f"{split}_fused_clean.csv.gz"
        header = _read_header(path)
        desired = [
            column
            for column in (
                "parcel_id",
                "year",
                "label_original_meta_sent",
                "label",
                "tile_id_meta_sent",
                "patch_name_meta_sent",
                "source_tile_ids_meta_recon",
                "total_pixels_reconstructed_meta_recon",
                "total_pixels_parcel_meta_sent",
                "dominant_pixel_share_meta_recon",
                "is_reconstructed_meta_recon",
            )
            if column in header
        ]
        try:
            frame = pd.read_csv(path, usecols=desired, nrows=row_limit)
        except Exception:
            frame = pd.read_csv(path, usecols=desired, nrows=row_limit, compression=None)
        frame = canonicalize_columns(frame)
        frame["source_split"] = split
        frame["source_row"] = np.arange(len(frame), dtype=np.int64)
        frame["split"] = split
        pieces.append(frame)
    combined = pd.concat(pieces, ignore_index=True)
    assert_unique_parcel_year(combined)
    return combined


def run_current_split_audit(
    config: ExperimentConfig,
    data_root: Path | None = None,
    row_limit: int | None = None,
    artifact_prefix: str = "current",
) -> dict[str, Any]:
    config.ensure_artifact_dirs()
    summary_rows = []
    overlap_rows = []
    class_rows = []
    for scenario in SCENARIOS:
        metadata = load_scenario_metadata(config, scenario, data_root=data_root, row_limit=row_limit)
        for cohort, cohort_frame in (
            ("all_clean_classes", metadata),
            ("paper_fixed_top10", metadata.loc[metadata["crop_id"].isin(CLASS_IDS)].copy()),
        ):
            split_summary = summarize_manifest(cohort_frame)
            split_summary.insert(0, "cohort", cohort)
            split_summary.insert(0, "scenario", scenario)
            summary_rows.append(split_summary)
            overlap = split_overlap_audit(cohort_frame)
            overlap.insert(0, "cohort", cohort)
            overlap.insert(0, "scenario", scenario)
            overlap_rows.append(overlap)
        model_cohort = metadata.loc[metadata["crop_id"].isin(CLASS_IDS)].copy()
        classes = (
            model_cohort.groupby(["split", "crop_id"], observed=True)
            .size()
            .rename("rows")
            .reset_index()
        )
        classes.insert(0, "scenario", scenario)
        classes["crop_name"] = classes["crop_id"].map(CLASS_NAMES).fillna(classes["crop_id"].astype(str))
        class_rows.append(classes)
    summary_frame = pd.concat(summary_rows, ignore_index=True)
    overlap_frame = pd.concat(overlap_rows, ignore_index=True)
    class_frame = pd.concat(class_rows, ignore_index=True)
    paths = {
        "summary": config.table_root / f"{artifact_prefix}_split_summary.csv",
        "overlap": config.table_root / f"{artifact_prefix}_parcel_overlap.csv",
        "class_balance": config.table_root / f"{artifact_prefix}_class_balance.csv",
    }
    summary_frame.to_csv(paths["summary"], index=False)
    overlap_frame.to_csv(paths["overlap"], index=False)
    class_frame.to_csv(paths["class_balance"], index=False)
    figure_paths = plot_current_overlap(overlap_frame, config.figure_root / f"{artifact_prefix}_parcel_overlap")
    return {
        "summary": summary_frame,
        "overlap": overlap_frame,
        "class_balance": class_frame,
        "paths": {name: str(path) for name, path in paths.items()},
        "figures": [str(path) for path in figure_paths],
    }


def _save_figure_pair(figure: Any, stem: Path) -> list[Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    figure.savefig(png, dpi=360, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    return [png, pdf]


def plot_current_overlap(overlap: pd.DataFrame, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    test_rows = overlap.loc[
        (overlap["split_b"] == "test")
        & ((overlap["cohort"] == "paper_fixed_top10") if "cohort" in overlap else True)
    ].copy()
    labels = test_rows["scenario"].str.replace("_", " ") + "\n" + test_rows["split_a"] + " vs test"
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].bar(labels, test_rows["parcel_overlap"], color="#8B5CF6")
    axes[0].set_title("Shared physical parcel IDs")
    axes[0].set_ylabel("Unique parcel IDs")
    axes[1].bar(labels, test_rows["parcel_overlap_pct_of_b"], color="#2563EB")
    axes[1].set_title("Share of test parcels seen before")
    axes[1].set_ylabel("Percent of test parcels")
    axes[2].bar(labels, test_rows["parcel_year_overlap"], color="#059669")
    axes[2].set_title("Shared parcel-year records")
    axes[2].set_ylabel("Unique parcel-year records")
    for axis in axes:
        axis.tick_params(axis="x", rotation=35, labelsize=8)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Current split geometry: parcel recurrence differs from record duplication")
    figure.tight_layout()
    paths = _save_figure_pair(figure, stem)
    plt.close(figure)
    return paths


def build_control_manifest_for_scenario(
    metadata: pd.DataFrame,
    scenario: str,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the preregistered S1/S2/S3 split rule to source metadata."""

    source = canonicalize_columns(metadata).copy()
    source = source.loc[source["crop_id"].isin(CLASS_IDS)].copy()
    missing_classes = sorted(set(CLASS_IDS) - set(source["crop_id"].unique()))
    if missing_classes:
        raise IntegrityError(f"Control cohort is missing frozen E05 classes: {missing_classes}")
    if "source_split" not in source.columns:
        source["source_split"] = source.get("split")
    if "source_row" not in source.columns:
        source["source_row"] = source.groupby("source_split", observed=True).cumcount()
    source["original_split"] = source["source_split"]
    if scenario == "S1_Regional":
        manifest = group_partition(source, fractions=(0.6, 0.2, 0.2), seed=seed)
        exclusions = pd.DataFrame(columns=[*source.columns, "exclusion_reason"])
    elif scenario in {"S2_Spatial", "S3_Temporal"}:
        development = source.loc[source["source_split"].isin(["train", "val"])].copy()
        fixed_test = source.loc[source["source_split"] == "test"].copy()
        if scenario == "S3_Temporal" and set(fixed_test["year"].unique()) != {2024}:
            raise IntegrityError(
                f"S3 fixed test must contain only 2024; found {sorted(fixed_test['year'].unique())}"
            )
        test_ids = set(fixed_test["parcel_id"])
        purge_mask = development["parcel_id"].isin(test_ids)
        exclusions = development.loc[purge_mask].copy()
        exclusions["exclusion_reason"] = "parcel_recurs_in_fixed_test"
        manifest, _ = partition_with_fixed_test(
            development=development,
            fixed_test=fixed_test,
            seed=seed,
            train_fraction_within_dev=0.75,
        )
    else:
        raise KeyError(scenario)
    assert_unique_parcel_year(manifest)
    assert_parcel_disjoint(manifest)
    manifest["scenario"] = scenario
    manifest["control"] = "parcel_disjoint"
    return manifest, exclusions


def build_s3_size_matched_manifest(
    source: pd.DataFrame,
    disjoint_manifest: pd.DataFrame,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct the preregistered leaky comparator with matched dev strata.

    Test remains the same 2024 set. Development is sampled from the unpurged
    2020--2023 pool to match disjoint crop-by-year row counts; therefore test IDs
    are deliberately allowed to recur in development.
    """

    data = canonicalize_columns(source).copy()
    data = data.loc[data["crop_id"].isin(CLASS_IDS)].copy()
    if "source_split" not in data.columns:
        data["source_split"] = data.get("split")
    if "source_row" not in data.columns:
        data["source_row"] = data.groupby("source_split", observed=True).cumcount()
    original_dev = data.loc[data["source_split"].isin(["train", "val"])].copy()
    fixed_test = data.loc[data["source_split"] == "test"].copy()
    target_dev = disjoint_manifest.loc[disjoint_manifest["split"].isin(["train", "val"])]
    targets = target_dev.groupby(["year", "crop_id"], observed=True).size().rename("target_rows")
    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    shortfalls = []
    for (year, crop_id), target in targets.items():
        candidates = original_dev.index[(original_dev["year"] == year) & (original_dev["crop_id"] == crop_id)].to_numpy()
        take = min(int(target), len(candidates))
        if take:
            selected_indices.extend(rng.choice(candidates, size=take, replace=False).tolist())
        shortfalls.append(
            {"year": int(year), "crop_id": int(crop_id), "target_rows": int(target), "available_rows": len(candidates), "selected_rows": take}
        )
    selected_dev = original_dev.loc[sorted(set(selected_indices))].copy()
    dev_manifest = group_partition(
        selected_dev,
        fractions=(0.75, 0.25),
        split_names=("train", "val"),
        seed=seed,
    )
    test_manifest = fixed_test.copy()
    test_manifest["split"] = "test"
    manifest = pd.concat([dev_manifest, test_manifest], ignore_index=True)
    manifest["scenario"] = "S3_Temporal"
    manifest["control"] = "size_matched_leaky"
    return manifest, pd.DataFrame(shortfalls)


def control_invariant_receipt(manifest: pd.DataFrame, allow_test_overlap: bool = False) -> dict[str, Any]:
    ids = {
        split: set(manifest.loc[manifest["split"] == split, "parcel_id"].astype(str))
        for split in SPLITS
    }
    intersections = {
        f"{a}_vs_{b}": len(ids[a] & ids[b]) for a, b in combinations(SPLITS, 2)
    }
    if allow_test_overlap and intersections.get("train_vs_val", 0):
        raise IntegrityError(f"Size-matched comparator still requires disjoint train/val: {intersections}")
    if not allow_test_overlap and any(intersections.values()):
        raise IntegrityError(f"Control manifest contains parcel overlap: {intersections}")
    if manifest.duplicated(["parcel_id", "year"]).any():
        raise IntegrityError("Control manifest contains duplicated parcel_id + year")
    return {
        "rows": int(len(manifest)),
        "parcels": int(manifest["parcel_id"].nunique()),
        "intersections": intersections,
        "id_set_hashes": {
            split: sha256_text("\n".join(sorted(ids[split]))) for split in SPLITS
        },
        "test_years": sorted(manifest.loc[manifest["split"] == "test", "year"].astype(int).unique().tolist()),
        "allow_test_overlap": bool(allow_test_overlap),
    }


def run_manifest_construction(
    config: ExperimentConfig,
    data_root: Path | None = None,
    row_limit: int | None = None,
    artifact_prefix: str = "",
) -> dict[str, Any]:
    config.ensure_artifact_dirs()
    receipts = {}
    summaries = []
    exclusions_all = []
    metadata_cache = {}
    for scenario in SCENARIOS:
        metadata = load_scenario_metadata(config, scenario, data_root=data_root, row_limit=row_limit)
        metadata_cache[scenario] = metadata
        manifest, exclusions = build_control_manifest_for_scenario(metadata, scenario, seed=config.seed)
        filename = f"{artifact_prefix}{scenario}_parcel_disjoint_manifest.csv.gz"
        path = config.manifest_root / filename
        manifest.to_csv(path, index=False, compression="gzip")
        receipt = control_invariant_receipt(manifest)
        receipt["manifest"] = str(path)
        receipts[scenario] = receipt
        summary = summarize_manifest(manifest)
        summary.insert(0, "scenario", scenario)
        summary["control"] = "parcel_disjoint"
        summaries.append(summary)
        if not exclusions.empty:
            exclusions = exclusions.copy()
            exclusions["scenario"] = scenario
            exclusions_all.append(exclusions)
    s3_matched, matching = build_s3_size_matched_manifest(
        metadata_cache["S3_Temporal"],
        pd.read_csv(receipts["S3_Temporal"]["manifest"]),
        seed=config.seed,
    )
    matched_path = config.manifest_root / f"{artifact_prefix}S3_Temporal_size_matched_leaky_manifest.csv.gz"
    s3_matched.to_csv(matched_path, index=False, compression="gzip")
    matched_receipt = control_invariant_receipt(s3_matched, allow_test_overlap=True)
    matched_receipt["manifest"] = str(matched_path)
    receipts["S3_Temporal_size_matched"] = matched_receipt
    matching_path = config.table_root / f"{artifact_prefix}s3_size_matching.csv"
    matching.to_csv(matching_path, index=False)
    summary_frame = pd.concat(summaries, ignore_index=True)
    summary_path = config.table_root / f"{artifact_prefix}control_split_summary.csv"
    summary_frame.to_csv(summary_path, index=False)
    exclusion_frame = pd.concat(exclusions_all, ignore_index=True) if exclusions_all else pd.DataFrame()
    exclusion_path = config.table_root / f"{artifact_prefix}control_exclusions.csv"
    exclusion_frame.to_csv(exclusion_path, index=False)
    receipt_path = config.manifest_root / f"{artifact_prefix}control_invariants.json"
    save_json(receipts, receipt_path)
    return {
        "receipts": receipts,
        "summary": summary_frame,
        "exclusions": exclusion_frame,
        "matching": matching,
        "paths": {
            "summary": str(summary_path),
            "exclusions": str(exclusion_path),
            "matching": str(matching_path),
            "invariants": str(receipt_path),
        },
    }


def read_raw_identity_data(
    config: ExperimentConfig,
    scenario: str = "S3_Temporal",
    row_limit: int | None = None,
) -> pd.DataFrame:
    """Read raw centroid evidence; coordinates are evidence, never an ID definition."""

    pieces = []
    for split in SPLITS:
        path = config.split_path(scenario, split, raw=True)
        if not path.is_file():
            continue
        header = _read_header(path)
        desired = [
            column
            for column in (
                "parcel_id",
                "year",
                "label_original_meta_sent",
                "label",
                "lon_mean_meta_alph",
                "lat_mean_meta_alph",
                "pixels_count_meta_sent",
                "area_total_meta_alph",
            )
            if column in header
        ]
        if not {"parcel_id", "year", "lon_mean_meta_alph", "lat_mean_meta_alph"}.issubset(desired):
            continue
        try:
            frame = pd.read_csv(path, usecols=desired, nrows=row_limit)
        except Exception:
            frame = pd.read_csv(path, usecols=desired, nrows=row_limit, compression=None)
        frame = canonicalize_columns(frame)
        frame = frame.loc[frame["crop_id"].isin(CLASS_IDS)].copy()
        frame["source_split"] = split
        pieces.append(frame)
    if not pieces:
        return pd.DataFrame()
    return pd.concat(pieces, ignore_index=True)


def aggregate_fragment_centroids(raw: pd.DataFrame) -> pd.DataFrame:
    required = {"parcel_id", "year", "lon_mean_meta_alph", "lat_mean_meta_alph"}
    missing = required - set(raw.columns)
    if missing:
        raise KeyError(f"Missing centroid columns: {sorted(missing)}")
    data = raw.copy()
    data["parcel_id"] = data["parcel_id"].astype(str)
    weight_col = next(
        (column for column in ("pixels_count_meta_sent", "area_total_meta_alph") if column in data.columns),
        None,
    )
    weights = (
        pd.to_numeric(data[weight_col], errors="coerce").fillna(0).clip(lower=0)
        if weight_col
        else pd.Series(1.0, index=data.index)
    )
    weights = weights.where(weights > 0, 1.0)
    data["_weight"] = weights
    data["_weighted_lon"] = pd.to_numeric(data["lon_mean_meta_alph"], errors="coerce") * weights
    data["_weighted_lat"] = pd.to_numeric(data["lat_mean_meta_alph"], errors="coerce") * weights
    grouped = (
        data.dropna(subset=["_weighted_lon", "_weighted_lat"])
        .groupby(["parcel_id", "year"], observed=True)
        .agg(
            weight_sum=("_weight", "sum"),
            weighted_lon=("_weighted_lon", "sum"),
            weighted_lat=("_weighted_lat", "sum"),
            fragments=("parcel_id", "size"),
        )
        .reset_index()
    )
    grouped["longitude"] = grouped["weighted_lon"] / grouped["weight_sum"]
    grouped["latitude"] = grouped["weighted_lat"] / grouped["weight_sum"]
    return grouped[["parcel_id", "year", "longitude", "latitude", "weight_sum", "fragments"]]


def parcel_spatial_consistency(centroids: pd.DataFrame) -> pd.DataFrame:
    data = centroids.sort_values(["parcel_id", "year"]).copy()
    previous = data.groupby("parcel_id", observed=True)[["year", "longitude", "latitude"]].shift()
    valid = previous.notna().all(axis=1)
    result = data.loc[valid, ["parcel_id", "year", "longitude", "latitude"]].copy()
    result["previous_year"] = previous.loc[valid, "year"].astype(int)
    result["year_gap"] = result["year"] - result["previous_year"]
    result["displacement_m"] = [
        haversine_m(lat0, lon0, lat1, lon1)
        for lat0, lon0, lat1, lon1 in zip(
            previous.loc[valid, "latitude"],
            previous.loc[valid, "longitude"],
            result["latitude"],
            result["longitude"],
        )
    ]
    return result.reset_index(drop=True)


def load_alphaearth_identity_features(
    config: ExperimentConfig,
    scenario: str = "S3_Temporal",
    data_root: Path | None = None,
    row_limit: int | None = None,
) -> pd.DataFrame:
    root = Path(data_root) if data_root is not None else config.data_root
    pieces = []
    for split in SPLITS:
        path = root / SCENARIOS[scenario] / f"{split}_fused_clean.csv.gz"
        header = _read_header(path)
        feature_columns = sorted(
            [column for column in header if column.startswith("A") and "_mean_vec_alph" in column],
            key=lambda value: int(value[1:3]),
        )
        desired = [
            column
            for column in (
                "parcel_id",
                "year",
                "label_original_meta_sent",
                "label",
                "tile_id_meta_sent",
            )
            if column in header
        ] + feature_columns
        try:
            frame = pd.read_csv(path, usecols=desired, nrows=row_limit)
        except Exception:
            frame = pd.read_csv(path, usecols=desired, nrows=row_limit, compression=None)
        frame = canonicalize_columns(frame)
        frame["source_split"] = split
        pieces.append(frame)
    combined = pd.concat(pieces, ignore_index=True)
    combined = combined.loc[combined["crop_id"].isin(CLASS_IDS)].copy()
    assert_unique_parcel_year(combined)
    return combined


def different_parcel_similarity_control(
    frame: pd.DataFrame,
    n_pairs: int,
    seed: int = SEED,
) -> pd.DataFrame:
    """Deterministic crop/tile/year-pair matched different-parcel control."""

    data = canonicalize_columns(frame).copy()
    features = sorted(
        [column for column in data.columns if column.startswith("A") and "_mean_vec_alph" in column],
        key=lambda value: int(value[1:3]),
    )
    if not features:
        raise IntegrityError("AlphaEarth mean embedding columns unavailable")
    has_tile = "tile_id_meta_sent" in data
    same_pairs = adjacent_year_pairs(data).merge(
        data[["parcel_id", "year", "crop_id"] + (["tile_id_meta_sent"] if has_tile else [])],
        left_on=["parcel_id", "year_from"],
        right_on=["parcel_id", "year"],
        how="left",
    )
    same_pairs = same_pairs.head(n_pairs).reset_index(drop=True)
    data = data.reset_index(drop=True)
    by_crop_year = {
        key: group.index.to_numpy(dtype=np.int64)
        for key, group in data.groupby(["year", "crop_id"], sort=False, observed=True)
    }
    by_year = {
        int(key): group.index.to_numpy(dtype=np.int64)
        for key, group in data.groupby("year", sort=False, observed=True)
    }
    by_crop_tile_year = (
        {
            key: group.index.to_numpy(dtype=np.int64)
            for key, group in data.groupby(["year", "crop_id", "tile_id_meta_sent"], sort=False, observed=True)
        }
        if has_tile
        else {}
    )
    identity_index = {
        (parcel_id, int(year)): int(index)
        for index, (parcel_id, year) in enumerate(zip(data["parcel_id"], data["year"]))
    }
    parcel_values = data["parcel_id"].to_numpy()
    rng = np.random.default_rng(seed)
    output = []
    for pair in same_pairs.itertuples(index=False):
        candidate_indices = np.empty(0, dtype=np.int64)
        match_level = "crop+year"
        if has_tile and hasattr(pair, "tile_id_meta_sent"):
            candidate_indices = by_crop_tile_year.get(
                (int(pair.year_to), int(pair.crop_id), pair.tile_id_meta_sent),
                candidate_indices,
            )
            candidate_indices = candidate_indices[parcel_values[candidate_indices] != pair.parcel_id]
            if candidate_indices.size:
                match_level = "crop+tile+year"
        if not candidate_indices.size:
            candidate_indices = by_crop_year.get(
                (int(pair.year_to), int(pair.crop_id)), np.empty(0, dtype=np.int64)
            )
            candidate_indices = candidate_indices[parcel_values[candidate_indices] != pair.parcel_id]
            match_level = "crop+year"
        if not candidate_indices.size:
            candidate_indices = by_year.get(int(pair.year_to), np.empty(0, dtype=np.int64))
            candidate_indices = candidate_indices[parcel_values[candidate_indices] != pair.parcel_id]
            match_level = "year"
        if not candidate_indices.size:
            continue
        other = data.iloc[int(candidate_indices[int(rng.integers(0, len(candidate_indices)))])]
        origin = data.iloc[identity_index[(pair.parcel_id, int(pair.year_from))]]
        a = origin[features].to_numpy(dtype=float)[None, :]
        b = other[features].to_numpy(dtype=float)[None, :]
        output.append(
            {
                "parcel_id_from": pair.parcel_id,
                "parcel_id_to": other["parcel_id"],
                "year_from": int(pair.year_from),
                "year_to": int(pair.year_to),
                "crop_id": int(pair.crop_id),
                "match_level": match_level,
                "cosine_similarity": float(cosine_similarity(a, b)[0]),
                "euclidean_distance": float(np.linalg.norm(a - b)),
            }
        )
    return pd.DataFrame(output)


def run_identity_persistence_audit(
    config: ExperimentConfig,
    data_root: Path | None = None,
    row_limit: int | None = None,
    artifact_prefix: str = "",
) -> dict[str, Any]:
    config.ensure_artifact_dirs()
    alpha = load_alphaearth_identity_features(config, data_root=data_root, row_limit=row_limit)
    temporal = alphaearth_temporal_similarity(alpha)
    persistence = label_persistence_table(alpha)
    raw = read_raw_identity_data(config, row_limit=row_limit)
    identity_status = "available"
    if raw.empty:
        centroids = pd.DataFrame()
        displacement = pd.DataFrame()
        identity_status = "unavailable: raw coordinate columns or files not present"
    else:
        centroids = aggregate_fragment_centroids(raw)
        displacement = parcel_spatial_consistency(centroids)
    control_pairs = different_parcel_similarity_control(alpha, n_pairs=len(temporal), seed=config.seed)
    paths = {
        "embedding_pairs": config.table_root / f"{artifact_prefix}alphaearth_same_parcel_pairs.csv.gz",
        "different_parcel_pairs": config.table_root / f"{artifact_prefix}alphaearth_different_parcel_control.csv.gz",
        "label_persistence": config.table_root / f"{artifact_prefix}crop_label_persistence.csv",
        "centroids": config.table_root / f"{artifact_prefix}parcel_year_centroids.csv.gz",
        "displacement": config.table_root / f"{artifact_prefix}parcel_centroid_displacement.csv.gz",
    }
    temporal.to_csv(paths["embedding_pairs"], index=False, compression="gzip")
    control_pairs.to_csv(paths["different_parcel_pairs"], index=False, compression="gzip")
    persistence.to_csv(paths["label_persistence"], index=False)
    centroids.to_csv(paths["centroids"], index=False, compression="gzip")
    displacement.to_csv(paths["displacement"], index=False, compression="gzip")
    return {
        "identity_status": identity_status,
        "embedding_summary": temporal.groupby("crop_group", observed=True)[["cosine_similarity", "euclidean_distance"]].agg(["count", "median", "mean"]),
        "different_parcel_summary": control_pairs.groupby("match_level", observed=True)[["cosine_similarity", "euclidean_distance"]].agg(["count", "median", "mean"]) if not control_pairs.empty else pd.DataFrame(),
        "label_persistence": persistence,
        "displacement_summary": displacement["displacement_m"].describe() if not displacement.empty else pd.Series(dtype=float),
        "paths": {name: str(path) for name, path in paths.items()},
    }


def canonical_prediction_paths(config: ExperimentConfig, scenario: str) -> dict[str, Path]:
    root = (
        config.canonical_output_root
        / "E05_contextual_meta_learner_benchmark_clean_taxonomy"
        / scenario
    )
    return {
        "sentinel": root / "predictions" / "preds_sentinel_test.csv",
        "alphaearth": root / "predictions" / "preds_alpha_test.csv",
        "e05_selected": root / "predictions" / "preds_meta_fusion_test.csv",
        "class_mapping": root / "reports" / "class_index_mapping.csv",
    }


def _prediction_vector(frame: pd.DataFrame, model: str) -> np.ndarray:
    explicit = {
        "e05_selected": "pred_meta_fusion",
        "sentinel": "pred_label",
        "alphaearth": "pred_label",
    }.get(model)
    if explicit and explicit in frame.columns:
        return frame[explicit].to_numpy(dtype=int)
    columns = probability_columns(frame)
    if not columns:
        raise IntegrityError(f"No prediction or probability columns for {model}")
    def suffix(column: str) -> int:
        try:
            return int(column.rsplit("_", 1)[-1])
        except ValueError:
            return 10**9
    columns = sorted(columns, key=suffix)
    return frame[columns].to_numpy(dtype=float).argmax(axis=1)


def load_current_predictions(
    config: ExperimentConfig,
    scenario: str,
    metadata: pd.DataFrame,
) -> pd.DataFrame:
    paths = canonical_prediction_paths(config, scenario)
    missing = [str(path) for name, path in paths.items() if name != "class_mapping" and not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing canonical E05 predictions: {missing}")
    mapping = pd.read_csv(paths["class_mapping"]).sort_values("class_index")
    code_to_index = dict(zip(mapping["class_original"].astype(int), mapping["class_index"].astype(int)))
    index_to_code = dict(zip(mapping["class_index"].astype(int), mapping["class_original"].astype(int)))
    meta = canonicalize_columns(metadata).copy()
    meta = meta.loc[meta["crop_id"].isin(code_to_index)].copy()
    meta["true_label"] = meta["crop_id"].map(code_to_index)
    if meta["true_label"].isna().any():
        unknown = sorted(meta.loc[meta["true_label"].isna(), "crop_id"].unique().tolist())
        raise IntegrityError(f"Unknown test classes relative to E05 mapping: {unknown}")
    result = meta[["parcel_id", "year", "crop_id", "true_label"]].reset_index(drop=True)
    for model in ("sentinel", "alphaearth", "e05_selected"):
        predictions = pd.read_csv(paths[model])
        assert_prediction_alignment(result, predictions)
        result[f"pred_{model}"] = _prediction_vector(predictions, model)
        result[f"pred_{model}_crop_id"] = result[f"pred_{model}"].map(index_to_code)
    return result


def seen_unseen_diagnostics(attached: pd.DataFrame, train_metadata: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = attached.copy()
    frame["exposure"] = seen_unseen_flags(frame, train_metadata).to_numpy()
    model_columns = [
        column
        for column in frame.columns
        if column.startswith("pred_") and not column.endswith("_crop_id")
    ]
    overall_rows = []
    crop_rows = []
    for exposure, subset in frame.groupby("exposure", observed=True):
        for model_column in model_columns:
            overall_rows.append(
                {
                    "exposure": exposure,
                    "model": model_column.removeprefix("pred_"),
                    "rows": len(subset),
                    "parcels": subset["parcel_id"].nunique(),
                    "macro_f1": macro_f1(subset["true_label"].to_numpy(), subset[model_column].to_numpy()),
                    "accuracy": accuracy(subset["true_label"].to_numpy(), subset[model_column].to_numpy()),
                }
            )
        crop_metrics_frame = per_crop_metrics(
            subset["crop_id"].to_numpy(),
            {
                model_column.removeprefix("pred_"): subset[f"{model_column}_crop_id"].to_numpy(dtype=int)
                for model_column in model_columns
            },
            class_ids=tuple(mapping for mapping in CLASS_IDS),
        )
        crop_metrics_frame.insert(0, "exposure", exposure)
        crop_rows.append(crop_metrics_frame)
    return pd.DataFrame(overall_rows), pd.concat(crop_rows, ignore_index=True)


def run_seen_unseen_audit(
    config: ExperimentConfig,
    data_root: Path | None = None,
    row_limit: int | None = None,
    artifact_prefix: str = "",
) -> dict[str, Any]:
    config.ensure_artifact_dirs()
    overall_all = []
    crop_all = []
    attached_paths = {}
    for scenario in SCENARIOS:
        metadata = load_scenario_metadata(config, scenario, data_root=data_root, row_limit=row_limit)
        model_metadata = metadata.loc[metadata["crop_id"].isin(CLASS_IDS)].copy()
        train = model_metadata.loc[model_metadata["source_split"] == "train"].copy()
        test = model_metadata.loc[model_metadata["source_split"] == "test"].copy()
        attached = load_current_predictions(config, scenario, test)
        overall, crops = seen_unseen_diagnostics(attached, train)
        overall.insert(0, "scenario", scenario)
        crops.insert(0, "scenario", scenario)
        overall_all.append(overall)
        crop_all.append(crops)
        attached_path = config.table_root / f"{artifact_prefix}{scenario}_current_test_exposure.csv.gz"
        attached.to_csv(attached_path, index=False, compression="gzip")
        attached_paths[scenario] = str(attached_path)
    overall_frame = pd.concat(overall_all, ignore_index=True)
    crop_frame = pd.concat(crop_all, ignore_index=True)
    overall_path = config.table_root / f"{artifact_prefix}current_seen_unseen_metrics.csv"
    crop_path = config.table_root / f"{artifact_prefix}current_seen_unseen_crop_metrics.csv"
    overall_frame.to_csv(overall_path, index=False)
    crop_frame.to_csv(crop_path, index=False)
    figure_paths = plot_seen_unseen(overall_frame, config.figure_root / f"{artifact_prefix}current_seen_unseen_delta")
    return {
        "overall": overall_frame,
        "crop": crop_frame,
        "attached_paths": attached_paths,
        "paths": {"overall": str(overall_path), "crop": str(crop_path)},
        "figures": [str(path) for path in figure_paths],
    }


def plot_seen_unseen(metrics: pd.DataFrame, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    pivot = metrics.pivot_table(index=["scenario", "exposure", "rows"], columns="model", values="macro_f1").reset_index()
    if not {"sentinel", "e05_selected"}.issubset(pivot.columns):
        raise IntegrityError("Seen/unseen plot requires Sentinel and E05 selected metrics")
    pivot["fusion_minus_sentinel"] = pivot["e05_selected"] - pivot["sentinel"]
    labels = pivot["scenario"].str.replace("_", " ") + "\n" + pivot["exposure"] + " (n=" + pivot["rows"].map(lambda value: f"{int(value):,}") + ")"
    colors = pivot["exposure"].map({"seen": "#7C3AED", "unseen": "#2563EB"})
    figure, axis = plt.subplots(figsize=(11, 5.5))
    axis.bar(labels, pivot["fusion_minus_sentinel"], color=colors)
    axis.axhline(0, color="#111827", linewidth=1)
    axis.set_ylabel("Macro-F1 difference")
    axis.set_title("Current E05 fusion gain for seen and unseen test parcels\nDescriptive diagnostic; not a causal estimate")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    paths = _save_figure_pair(figure, stem)
    plt.close(figure)
    return paths


def discover_model_columns(path: Path) -> dict[str, list[str]]:
    """Discover features in the exact channel order expected by canonical models."""

    columns = _read_header(path)
    sentinel_candidates = [
        column
        for column in columns
        if "_vec_sent" in column and ("_mean_" in column or "_std_" in column)
    ]
    parsed_sentinel = []
    for column in sentinel_candidates:
        parts = column.split("_")
        if len(parts) >= 4 and parts[1].isdigit() and parts[2] in {"mean", "std"}:
            parsed_sentinel.append((parts[0], int(parts[1]), parts[2], column))
    sentinel = []
    for band in sorted({value[0] for value in parsed_sentinel}):
        for statistic in ("mean", "std"):
            for month in sorted({value[1] for value in parsed_sentinel}):
                match = [
                    column
                    for parsed_band, parsed_month, parsed_stat, column in parsed_sentinel
                    if parsed_band == band and parsed_month == month and parsed_stat == statistic
                ]
                if match:
                    sentinel.append(match[0])
    alpha = []
    for dimension in range(1, 65):
        for statistic in ("mean", "std"):
            candidate = f"A{dimension:02d}_{statistic}_vec_alph"
            if candidate in columns:
                alpha.append(candidate)
    context = [
        column
        for column in (
            "total_pixels_reconstructed_meta_recon",
            "total_pixels_parcel_meta_sent",
            "pixels_count_meta_sent",
            "dominant_pixel_share_meta_recon",
            "is_reconstructed_meta_recon",
        )
        if column in columns
    ]
    if not sentinel or not alpha:
        raise IntegrityError(f"Missing Sentinel or AlphaEarth features in {path}")
    return {"sentinel": sentinel, "alphaearth": alpha, "context": context}


def _encode_targets(values: Sequence[int]) -> np.ndarray:
    mapping = {code: index for index, code in enumerate(CLASS_IDS)}
    series = pd.Series(values).map(mapping)
    if series.isna().any():
        unknown = sorted(pd.Series(values)[series.isna()].unique().tolist())
        raise IntegrityError(f"Unknown classes outside the fixed ten-class taxonomy: {unknown}")
    return series.to_numpy(dtype=np.int64)


def _prepare_sentinel_arrays(
    frames: Mapping[str, pd.DataFrame],
    feature_columns: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    arrays = {}
    labels = {}
    train = frames["train"][list(feature_columns)].to_numpy(dtype=np.float32)
    train = np.nan_to_num(train, nan=0.0, posinf=0.0, neginf=0.0)
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    months = sorted({int(column.split("_")[1]) for column in feature_columns})
    time_steps = len(months)
    if len(feature_columns) % time_steps:
        raise IntegrityError("Sentinel feature count is not divisible by time steps")
    for split, frame in frames.items():
        values = frame[list(feature_columns)].to_numpy(dtype=np.float32)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        arrays[split] = ((values - mean) / std).reshape(
            len(frame), len(feature_columns) // time_steps, time_steps
        )
        labels[split] = _encode_targets(frame["crop_id"])
    return arrays, labels, mean, std


def _prepare_alpha_arrays(
    frames: Mapping[str, pd.DataFrame],
    feature_columns: Sequence[str],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    arrays = {}
    labels = {}
    train = frames["train"][list(feature_columns)].to_numpy(dtype=np.float32)
    train = np.nan_to_num(train, nan=0.0, posinf=0.0, neginf=0.0)
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train.std(axis=0, dtype=np.float64).astype(np.float32)
    std[std < 1e-6] = 1.0
    for split, frame in frames.items():
        values = frame[list(feature_columns)].to_numpy(dtype=np.float32)
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        arrays[split] = (values - mean) / std
        labels[split] = _encode_targets(frame["crop_id"])
    return arrays, labels, mean, std


def _load_expert_definitions(config: ExperimentConfig) -> tuple[Any, Any, Any]:
    scripts = str(config.scripts_root)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    try:
        from sentinel_ablation_utils import SentinelStdGatedCNN, make_loss
        from alphaearth_ablation_utils import AlphaEarthTabResNet
    except ImportError as error:
        raise RuntimeError(
            "Canonical expert dependencies are unavailable. On the GPU server, activate the same "
            "environment used for E05 (torch, polars, scikit-learn)."
        ) from error
    return SentinelStdGatedCNN, AlphaEarthTabResNet, make_loss


def _torch_probabilities(model: Any, values: np.ndarray, device: Any, batch_size: int) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    loader = DataLoader(
        TensorDataset(torch.from_numpy(values.astype(np.float32, copy=False))),
        batch_size=batch_size,
        shuffle=False,
    )
    outputs = []
    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            outputs.append(torch.softmax(model(batch.to(device)), dim=1).cpu().numpy())
    return normalize_probabilities(np.vstack(outputs)).astype(np.float32)


def fit_control_expert(
    config: ExperimentConfig,
    modality: str,
    frames: Mapping[str, pd.DataFrame],
    feature_columns: Sequence[str],
    scenario: str,
    control_name: str,
    max_epochs: int | None = None,
    patience: int | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Fit the canonical expert architecture on manifest-filtered frames."""

    import time
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    SentinelModel, AlphaModel, make_loss = _load_expert_definitions(config)
    seed_everything(config.seed)
    smoke = config.mode == "SMOKE"
    epochs = int(max_epochs or (1 if smoke else int(os.environ.get("P1_MAX_EPOCHS", "80"))))
    early_patience = int(patience or (1 if smoke else int(os.environ.get("P1_PATIENCE", "12"))))
    fit_batch = int(batch_size or int(os.environ.get("P1_BATCH_SIZE", "2048")))
    eval_batch = int(os.environ.get("P1_EVAL_BATCH_SIZE", "8192"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if modality == "sentinel":
        arrays, labels, mean, std = _prepare_sentinel_arrays(frames, feature_columns)
        model = SentinelModel(arrays["train"].shape[1], len(CLASS_IDS)).to(device)
    elif modality == "alphaearth":
        arrays, labels, mean, std = _prepare_alpha_arrays(frames, feature_columns)
        model = AlphaModel(
            input_dim=arrays["train"].shape[1],
            num_classes=len(CLASS_IDS),
            hidden_dim=512,
            n_blocks=5,
            dropout=0.18,
        ).to(device)
    else:
        raise KeyError(modality)
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(arrays["train"].astype(np.float32, copy=False)),
            torch.from_numpy(labels["train"]),
        ),
        batch_size=fit_batch,
        shuffle=True,
        pin_memory=torch.cuda.is_available(),
    )
    criterion = make_loss("focal_smoothed_weighted", labels["train"], str(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)
    best_score = -np.inf
    best_state = None
    stale = 0
    history = []
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        epoch_started = time.time()
        for values, target in train_loader:
            values = values.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(values), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_probabilities = _torch_probabilities(model, arrays["val"], device, eval_batch)
        val_score = macro_f1(labels["val"], val_probabilities.argmax(axis=1), labels=range(len(CLASS_IDS)))
        scheduler.step(val_score)
        improved = val_score > best_score + 1e-5
        if improved:
            best_score = val_score
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "validation_macro_f1": float(val_score),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                "seconds": float(time.time() - epoch_started),
                "is_best": improved,
            }
        )
        print(
            f"[{scenario} | {control_name} | {modality}] epoch {epoch:03d}/{epochs} "
            f"loss={history[-1]['train_loss']:.5f} val Macro-F1={val_score:.5f}" + (" *" if improved else "")
        )
        if stale >= early_patience:
            break
    if best_state is None:
        raise RuntimeError(f"{modality} expert did not produce a valid checkpoint")
    model.load_state_dict(best_state)
    probabilities = {
        split: _torch_probabilities(model, arrays[split], device, eval_batch)
        for split in ("val", "test")
    }
    model_path = config.model_root / f"{scenario}_{control_name}_{modality}.pth"
    torch.save(
        {
            "state_dict": best_state,
            "feature_columns": list(feature_columns),
            "class_codes": CLASS_IDS,
            "mean": mean,
            "std": std,
            "scenario": scenario,
            "control": control_name,
            "seed": config.seed,
        },
        model_path,
    )
    history_frame = pd.DataFrame(history)
    history_path = config.table_root / f"{scenario}_{control_name}_{modality}_training_history.csv"
    history_frame.to_csv(history_path, index=False)
    return {
        "model_path": str(model_path),
        "history_path": str(history_path),
        "history": history_frame,
        "probabilities": probabilities,
        "labels": {split: labels[split] for split in ("val", "test")},
        "metadata": {split: frames[split][["parcel_id", "year", "crop_id"]].reset_index(drop=True) for split in ("val", "test")},
        "best_validation_macro_f1": float(best_score),
        "elapsed_seconds": float(time.time() - started),
    }


def _context_from_frames(
    sentinel_frame: pd.DataFrame,
    alpha_frame: pd.DataFrame,
    sentinel_features: Sequence[str],
    alpha_features: Sequence[str],
    context_columns: Sequence[str],
) -> pd.DataFrame:
    keys = ["parcel_id", "year", "crop_id"]
    sentinel_key = sentinel_frame[keys].reset_index(drop=True)
    alpha_key = alpha_frame[keys].reset_index(drop=True)
    if not sentinel_key.equals(alpha_key):
        raise IntegrityError("Sentinel and AlphaEarth frames are not row-aligned")
    context = sentinel_key.copy()
    for column in context_columns:
        if column in sentinel_frame:
            context[column] = sentinel_frame[column].to_numpy()
        elif column in alpha_frame:
            context[column] = alpha_frame[column].to_numpy()
    sentinel_std = [column for column in sentinel_features if "_std_vec_sent" in column]
    alpha_std = [column for column in alpha_features if "_std_vec_alph" in column]
    if sentinel_std:
        values = sentinel_frame[sentinel_std].to_numpy(dtype=float)
        context["sent_std_mean_all"] = np.nanmean(values, axis=1)
        context["sent_std_max_all"] = np.nanmax(values, axis=1)
    if alpha_std:
        values = alpha_frame[alpha_std].to_numpy(dtype=float)
        context["alph_std_mean_all"] = np.nanmean(values, axis=1)
        context["alph_std_max_all"] = np.nanmax(values, axis=1)
    return context


def save_prediction_bundle(
    path: Path,
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    scenario: str,
    control: str,
    model: str,
    seed: int,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_probabilities(probabilities).astype(np.float32)
    np.savez_compressed(
        path,
        parcel_id=metadata["parcel_id"].astype(str).to_numpy(),
        year=metadata["year"].to_numpy(dtype=np.int16),
        crop_id=metadata["crop_id"].to_numpy(dtype=np.int32),
        y_true=np.asarray(y_true, dtype=np.int16),
        probabilities=normalized,
        class_codes=np.asarray(CLASS_IDS, dtype=np.int32),
        scenario=np.asarray(scenario),
        control=np.asarray(control),
        model=np.asarray(model),
        seed=np.asarray(seed),
    )


def probability_diagnostics(probabilities: np.ndarray) -> dict[str, np.ndarray]:
    values = normalize_probabilities(probabilities)
    ordered = np.sort(values, axis=1)
    return {
        "pred": values.argmax(axis=1),
        "confidence": values.max(axis=1),
        "margin": ordered[:, -1] - ordered[:, -2],
        "entropy": -(values * np.log(np.clip(values, 1e-12, 1))).sum(axis=1)
        / np.log(values.shape[1]),
    }


def build_meta_features(
    sentinel_probabilities: np.ndarray,
    alphaearth_probabilities: np.ndarray,
    context: pd.DataFrame | None = None,
    include_context: bool = True,
) -> pd.DataFrame:
    """Rebuild E05's 39 probability or 46 contextual meta-features."""

    sentinel = normalize_probabilities(sentinel_probabilities)
    alpha = normalize_probabilities(alphaearth_probabilities)
    if sentinel.shape != alpha.shape:
        raise IntegrityError("Expert probability matrices are not aligned")
    sent_diag = probability_diagnostics(sentinel)
    alpha_diag = probability_diagnostics(alpha)
    data: dict[str, np.ndarray] = {}
    for class_index in range(sentinel.shape[1]):
        data[f"sent_prob_{class_index}"] = sentinel[:, class_index]
        data[f"alpha_prob_{class_index}"] = alpha[:, class_index]
        data[f"prob_diff_{class_index}"] = alpha[:, class_index] - sentinel[:, class_index]
    data.update(
        {
            "sent_conf": sent_diag["confidence"],
            "alpha_conf": alpha_diag["confidence"],
            "sent_margin": sent_diag["margin"],
            "alpha_margin": alpha_diag["margin"],
            "sent_entropy": sent_diag["entropy"],
            "alpha_entropy": alpha_diag["entropy"],
            "conf_gap_alpha_minus_sent": alpha_diag["confidence"] - sent_diag["confidence"],
            "entropy_gap_alpha_minus_sent": alpha_diag["entropy"] - sent_diag["entropy"],
            "experts_agree": (sent_diag["pred"] == alpha_diag["pred"]).astype(float),
        }
    )
    if include_context:
        if context is None or len(context) != len(sentinel):
            raise ValueError("Aligned context is required for contextual meta-features")

        def numeric(name: str, default: float) -> np.ndarray:
            if name not in context:
                return np.full(len(context), default, dtype=float)
            return pd.to_numeric(context[name], errors="coerce").fillna(default).to_numpy(dtype=float)

        size_source = next(
            (
                column
                for column in (
                    "total_pixels_reconstructed_meta_recon",
                    "total_pixels_parcel_meta_sent",
                    "pixels_count_meta_sent",
                    "dominant_pixels_meta_recon",
                )
                if column in context
            ),
            None,
        )
        pixels = numeric(size_source, 0) if size_source else np.zeros(len(context))
        data.update(
            {
                "log1p_parcel_pixels": np.log1p(np.clip(pixels, 0, None)),
                "sent_std_mean_all": numeric("sent_std_mean_all", 0),
                "sent_std_max_all": numeric("sent_std_max_all", 0),
                "alph_std_mean_all": numeric("alph_std_mean_all", 0),
                "alph_std_max_all": numeric("alph_std_max_all", 0),
                "dominant_pixel_share": numeric("dominant_pixel_share_meta_recon", 1),
                "is_reconstructed": numeric("is_reconstructed_meta_recon", 0),
            }
        )
    result = pd.DataFrame(data)
    expected = 3 * sentinel.shape[1] + 9 + (7 if include_context else 0)
    if result.shape[1] != expected:
        raise IntegrityError(f"E05 feature contract expected {expected} columns, got {result.shape[1]}")
    return result


def parcel_group_meta_split(
    metadata: pd.DataFrame,
    seed: int = SEED,
    select_fraction: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    assignment = group_partition(
        canonicalize_columns(metadata),
        fractions=(1 - select_fraction, select_fraction),
        split_names=("meta_fit", "meta_select"),
        seed=seed,
    )
    fit_indices = assignment.index[assignment["split"] == "meta_fit"].to_numpy(dtype=np.int64)
    select_indices = assignment.index[assignment["split"] == "meta_select"].to_numpy(dtype=np.int64)
    return fit_indices, select_indices, assignment[["parcel_id", "year", "crop_id", "split"]]


def _cap_stratified(indices: np.ndarray, labels: np.ndarray, cap: int, seed: int) -> np.ndarray:
    if cap <= 0 or len(indices) <= cap:
        return indices
    from sklearn.model_selection import train_test_split

    selected, _ = train_test_split(
        indices,
        train_size=cap,
        random_state=seed,
        stratify=labels[indices],
    )
    return np.sort(selected)


def _fit_tabm_reference(
    x_fit: pd.DataFrame,
    y_fit: np.ndarray,
    x_select: pd.DataFrame | None,
    y_select: np.ndarray | None,
    seed: int,
    max_epochs: int,
    patience: int,
    batch_size: int,
    fixed_epochs: int | None = None,
) -> dict[str, Any]:
    """Official TabM + piecewise embeddings, matching the E05 reference family."""

    import copy
    import torch
    import torch.nn.functional as torch_functional
    import rtdl_num_embeddings
    from sklearn.preprocessing import QuantileTransformer
    from tabm import TabM
    from torch.utils.data import DataLoader, TensorDataset

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    preprocessor = QuantileTransformer(
        n_quantiles=max(min(len(x_fit) // 30, 1000), 10),
        output_distribution="normal",
        subsample=min(len(x_fit), 200_000),
        random_state=seed,
    ).fit(x_fit)
    transformed = preprocessor.transform(x_fit).astype(np.float32)
    rng = np.random.default_rng(seed)
    bin_values = transformed[
        rng.choice(len(transformed), size=min(len(transformed), 200_000), replace=False)
    ]
    bins = rtdl_num_embeddings.compute_bins(torch.from_numpy(bin_values), n_bins=48)
    embeddings = rtdl_num_embeddings.PiecewiseLinearEmbeddings(
        bins, d_embedding=16, activation=False, version="B"
    )
    model = TabM.make(
        n_num_features=transformed.shape[1],
        cat_cardinalities=[],
        d_out=len(CLASS_IDS),
        num_embeddings=embeddings,
    ).to(device)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(transformed), torch.from_numpy(y_fit.astype(np.int64))),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-4)

    def predict(frame: pd.DataFrame) -> np.ndarray:
        values = preprocessor.transform(frame).astype(np.float32)
        prediction_loader = DataLoader(
            TensorDataset(torch.from_numpy(values)), batch_size=batch_size, shuffle=False
        )
        outputs = []
        model.eval()
        with torch.no_grad():
            for (batch,) in prediction_loader:
                logits = model(batch.to(device))
                outputs.append(logits.softmax(-1).mean(1).cpu().numpy())
        return normalize_probabilities(np.concatenate(outputs)).astype(np.float32)

    epochs = fixed_epochs if fixed_epochs is not None else max_epochs
    best_state = copy.deepcopy(model.state_dict())
    best_score = -np.inf
    best_epoch = 1
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for values, targets in loader:
            values = values.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(values)
            expanded = targets[:, None].expand(-1, logits.shape[1])
            loss = torch_functional.cross_entropy(logits.flatten(0, 1), expanded.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if fixed_epochs is None:
            if x_select is None or y_select is None:
                raise ValueError("Selection data required for early-stopped TabM")
            score = macro_f1(y_select, predict(x_select).argmax(axis=1), labels=range(len(CLASS_IDS)))
            improved = score > best_score + 1e-5
            if improved:
                best_score = score
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
        else:
            score = float("nan")
            improved = epoch == epochs
            if improved:
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append(
            {"epoch": epoch, "train_loss": float(np.mean(losses)), "meta_select_macro_f1": score, "is_best": improved}
        )
        if fixed_epochs is None and stale >= patience:
            break
    model.load_state_dict(best_state)
    return {
        "model": model,
        "preprocessor": preprocessor,
        "predict": predict,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "history": pd.DataFrame(history),
    }


def fit_e05_candidate_family(
    config: ExperimentConfig,
    validation_features: pd.DataFrame,
    test_features: pd.DataFrame,
    validation_labels: np.ndarray,
    test_labels: np.ndarray,
    validation_metadata: pd.DataFrame,
    scenario: str,
    control_name: str,
) -> dict[str, Any]:
    """Select E05-style candidates on a parcel-disjoint meta-select subset only."""

    import pickle
    from sklearn.base import clone
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    fit_indices, select_indices, assignment = parcel_group_meta_split(
        validation_metadata, seed=config.seed, select_fraction=0.30
    )
    assignment_path = config.manifest_root / f"{scenario}_{control_name}_meta_assignment.csv.gz"
    assignment.to_csv(assignment_path, index=False, compression="gzip")
    smoke = config.mode == "SMOKE"
    tree_cap = int(os.environ.get("P1_META_TREE_CAP", "5000" if smoke else "400000"))
    candidates: list[tuple[str, Any]] = [
        (
            "logit_context_plain",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=-1, C=1.0)),
                ]
            ),
        ),
        (
            "logit_context_balanced",
            Pipeline(
                [
                    ("scale", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=-1, class_weight="balanced", C=1.0)),
                ]
            ),
        ),
        (
            "hgb_context",
            HistGradientBoostingClassifier(
                learning_rate=0.04,
                max_iter=220 if not smoke else 10,
                max_leaf_nodes=63,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=config.seed,
            ),
        ),
        (
            "extratrees_context",
            ExtraTreesClassifier(
                n_estimators=240 if not smoke else 20,
                max_depth=28,
                max_features=0.7,
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=config.seed,
            ),
        ),
    ]
    availability = []
    try:
        from catboost import CatBoostClassifier

        candidates.append(
            (
                "catboost_context",
                CatBoostClassifier(
                    iterations=700 if not smoke else 20,
                    depth=8,
                    learning_rate=0.05,
                    l2_leaf_reg=5.0,
                    loss_function="MultiClass",
                    random_seed=config.seed,
                    allow_writing_files=False,
                    verbose=False,
                ),
            )
        )
        availability.append({"candidate": "catboost_context", "available": True, "status": "scheduled"})
    except ImportError as error:
        availability.append({"candidate": "catboost_context", "available": False, "status": str(error)})
    selection_rows = []
    fitted_specs = {}
    tabm_selection: dict[str, Any] | None = None
    for candidate_name, estimator in candidates:
        local_fit = fit_indices
        if candidate_name.startswith(("hgb", "extratrees", "catboost")):
            local_fit = _cap_stratified(fit_indices, validation_labels, tree_cap, config.seed)
        try:
            model = clone(estimator)
        except TypeError:
            model = estimator
        model.fit(validation_features.iloc[local_fit], validation_labels[local_fit])
        probabilities = normalize_probabilities(model.predict_proba(validation_features.iloc[select_indices]))
        score = macro_f1(
            validation_labels[select_indices],
            probabilities.argmax(axis=1),
            labels=range(len(CLASS_IDS)),
        )
        selection_rows.append(
            {
                "candidate": candidate_name,
                "meta_select_macro_f1": score,
                "fit_rows": len(local_fit),
                "select_rows": len(select_indices),
                "feature_count": validation_features.shape[1],
            }
        )
        fitted_specs[candidate_name] = estimator
        availability.append({"candidate": candidate_name, "available": True, "status": "evaluated_on_meta_select"})
    try:
        tabm_cap = int(os.environ.get("P1_TABM_MAX_FIT_ROWS", "3000" if smoke else "0"))
        tabm_fit_indices = _cap_stratified(fit_indices, validation_labels, tabm_cap, config.seed)
        tabm_selection = _fit_tabm_reference(
            validation_features.iloc[tabm_fit_indices],
            validation_labels[tabm_fit_indices],
            validation_features.iloc[select_indices],
            validation_labels[select_indices],
            seed=config.seed,
            max_epochs=2 if smoke else int(os.environ.get("P1_TABM_EPOCHS", "80")),
            patience=1 if smoke else int(os.environ.get("P1_TABM_PATIENCE", "12")),
            batch_size=int(os.environ.get("P1_TABM_BATCH_SIZE", "2048")),
        )
        selection_rows.append(
            {
                "candidate": "tabm_piecewise_context",
                "meta_select_macro_f1": float(tabm_selection["best_score"]),
                "fit_rows": len(tabm_fit_indices),
                "select_rows": len(select_indices),
                "feature_count": validation_features.shape[1],
            }
        )
        availability.append(
            {"candidate": "tabm_piecewise_context", "available": True, "status": "evaluated_on_meta_select"}
        )
        tabm_selection["history"].to_csv(
            config.table_root / f"{scenario}_{control_name}_tabm_selection_history.csv", index=False
        )
    except ImportError as error:
        availability.append(
            {"candidate": "tabm_piecewise_context", "available": False, "status": str(error)}
        )
        if config.mode == "FULL":
            raise RuntimeError(
                "FULL mode requires the official TabM dependencies used in E05: "
                "tabm and rtdl_num_embeddings"
            ) from error
    selection = pd.DataFrame(selection_rows).sort_values(
        ["meta_select_macro_f1", "candidate"], ascending=[False, True]
    )
    selected_name = str(selection.iloc[0]["candidate"])
    full_indices = np.arange(len(validation_labels))
    if selected_name == "tabm_piecewise_context":
        if tabm_selection is None:
            raise IntegrityError("TabM selected without a fitted validation candidate")
        tabm_cap = int(os.environ.get("P1_TABM_MAX_FIT_ROWS", "3000" if smoke else "0"))
        full_indices = _cap_stratified(full_indices, validation_labels, tabm_cap, config.seed + 1)
        final_tabm = _fit_tabm_reference(
            validation_features.iloc[full_indices],
            validation_labels[full_indices],
            None,
            None,
            seed=config.seed,
            max_epochs=int(tabm_selection["best_epoch"]),
            patience=1,
            batch_size=int(os.environ.get("P1_TABM_BATCH_SIZE", "2048")),
            fixed_epochs=int(tabm_selection["best_epoch"]),
        )
        test_probabilities = final_tabm["predict"](test_features)
        model_path = config.model_root / f"{scenario}_{control_name}_e05_{selected_name}.pth"
        import torch

        torch.save(
            {
                "state_dict": final_tabm["model"].state_dict(),
                "preprocessor": final_tabm["preprocessor"],
                "feature_names": list(validation_features.columns),
                "best_epoch": int(tabm_selection["best_epoch"]),
            },
            model_path,
        )
    else:
        final_estimator = fitted_specs[selected_name]
        try:
            final_model = clone(final_estimator)
        except TypeError:
            final_model = final_estimator
        if selected_name.startswith(("hgb", "extratrees", "catboost")):
            full_indices = _cap_stratified(full_indices, validation_labels, tree_cap, config.seed + 1)
        final_model.fit(validation_features.iloc[full_indices], validation_labels[full_indices])
        test_probabilities = normalize_probabilities(final_model.predict_proba(test_features)).astype(np.float32)
        model_path = config.model_root / f"{scenario}_{control_name}_e05_{selected_name}.pkl"
        if selected_name.startswith("catboost"):
            model_path = model_path.with_suffix(".cbm")
            final_model.save_model(str(model_path))
        else:
            with model_path.open("wb") as handle:
                pickle.dump(final_model, handle)
    selection["selected"] = selection["candidate"] == selected_name
    selection_path = config.table_root / f"{scenario}_{control_name}_e05_validation_selection.csv"
    availability_path = config.table_root / f"{scenario}_{control_name}_e05_candidate_availability.csv"
    selection.to_csv(selection_path, index=False)
    pd.DataFrame(availability).drop_duplicates("candidate", keep="last").to_csv(availability_path, index=False)
    return {
        "selected_candidate": selected_name,
        "selection": selection,
        "test_probabilities": test_probabilities,
        "test_macro_f1": macro_f1(test_labels, test_probabilities.argmax(axis=1), labels=range(len(CLASS_IDS))),
        "model_path": str(model_path),
        "selection_path": str(selection_path),
        "meta_assignment_path": str(assignment_path),
    }


def fit_e07_router(
    config: ExperimentConfig,
    validation_features: pd.DataFrame,
    test_features: pd.DataFrame,
    sentinel_validation: np.ndarray,
    alpha_validation: np.ndarray,
    sentinel_test: np.ndarray,
    alpha_test: np.ndarray,
    validation_labels: np.ndarray,
    test_labels: np.ndarray,
    validation_metadata: pd.DataFrame,
    scenario: str,
    control_name: str,
) -> dict[str, Any]:
    """Select and refit the canonical E07 regularized scalar router."""

    import torch

    scripts = str(config.scripts_root)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from e07_dynamic_ensembler import RouterConfig, fit_fixed_epochs, predict_model, train_model

    fit_indices, select_indices, _ = parcel_group_meta_split(validation_metadata, seed=config.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    smoke = config.mode == "SMOKE"
    dropout_values = (0.10,) if smoke else (0.10, 0.25, 0.40)
    penalty_values = (0.0,) if smoke else (0.0, 0.01, 0.03)
    candidates = []
    results = {}
    for dropout in dropout_values:
        for penalty in penalty_values:
            name = f"regularized_context_drop{dropout:.2f}_pen{penalty:.3f}"
            router_config = RouterConfig(
                name=name,
                model_type="router",
                expert_dropout=dropout,
                high_confidence_penalty=penalty,
                max_epochs=2 if smoke else 80,
                patience=1 if smoke else 12,
                batch_size=int(os.environ.get("P1_ROUTER_BATCH_SIZE", "8192")),
                seed=config.seed,
            )
            result = train_model(
                router_config,
                validation_features.iloc[fit_indices],
                sentinel_validation[fit_indices],
                alpha_validation[fit_indices],
                validation_labels[fit_indices],
                validation_features.iloc[select_indices],
                sentinel_validation[select_indices],
                alpha_validation[select_indices],
                validation_labels[select_indices],
                device,
            )
            candidates.append(
                {
                    "candidate": name,
                    "meta_select_macro_f1": result.best_macro_f1,
                    "best_epoch": result.best_epoch,
                    "expert_dropout": dropout,
                    "high_confidence_penalty": penalty,
                }
            )
            results[name] = result
    selection = pd.DataFrame(candidates).sort_values(
        ["meta_select_macro_f1", "candidate"], ascending=[False, True]
    )
    selected_name = str(selection.iloc[0]["candidate"])
    selected = results[selected_name]
    final = fit_fixed_epochs(
        selected.config,
        validation_features,
        sentinel_validation,
        alpha_validation,
        validation_labels,
        epochs=max(1, selected.best_epoch),
        device=device,
    )
    test_probabilities, gate = predict_model(
        final,
        test_features,
        sentinel_test,
        alpha_test,
        device=device,
    )
    selection["selected"] = selection["candidate"] == selected_name
    selection_path = config.table_root / f"{scenario}_{control_name}_e07_validation_selection.csv"
    selection.to_csv(selection_path, index=False)
    model_path = config.model_root / f"{scenario}_{control_name}_e07_router.pt"
    torch.save(
        {
            "state_dict": final.state_dict,
            "config": final.metadata(),
            "scaler_mean": final.scaler_mean,
            "scaler_scale": final.scaler_scale,
        },
        model_path,
    )
    return {
        "selected_candidate": selected_name,
        "selection": selection,
        "test_probabilities": normalize_probabilities(test_probabilities).astype(np.float32),
        "gate": gate.astype(np.float32),
        "test_macro_f1": macro_f1(test_labels, np.asarray(test_probabilities).argmax(axis=1), labels=range(len(CLASS_IDS))),
        "model_path": str(model_path),
        "selection_path": str(selection_path),
    }


def _model_metrics_row(
    scenario: str,
    control_name: str,
    model: str,
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    predictions = normalize_probabilities(probabilities).argmax(axis=1)
    return {
        "scenario": scenario,
        "control": control_name,
        "model": model,
        "rows": len(y_true),
        "macro_f1": macro_f1(y_true, predictions, labels=range(len(CLASS_IDS))),
        "accuracy": accuracy(y_true, predictions),
    }


def _crop_metrics_from_index_predictions(
    metadata: pd.DataFrame,
    y_true: np.ndarray,
    model_probabilities: Mapping[str, np.ndarray],
    scenario: str,
    control_name: str,
) -> pd.DataFrame:
    rows = []
    for class_index, crop_code in enumerate(CLASS_IDS):
        truth_mask = np.asarray(y_true) == class_index
        for model, probabilities in model_probabilities.items():
            prediction = normalize_probabilities(probabilities).argmax(axis=1)
            tp = np.sum(truth_mask & (prediction == class_index))
            fp = np.sum(~truth_mask & (prediction == class_index))
            fn = np.sum(truth_mask & (prediction != class_index))
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            rows.append(
                {
                    "scenario": scenario,
                    "control": control_name,
                    "crop_id": crop_code,
                    "crop_name": CLASS_NAMES[crop_code],
                    "crop_group": crop_group(crop_code),
                    "model": model,
                    "support_rows": int(truth_mask.sum()),
                    "support_parcels": int(metadata.loc[truth_mask, "parcel_id"].nunique()),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1),
                }
            )
    return pd.DataFrame(rows)


def run_control_scenario(
    config: ExperimentConfig,
    scenario: str,
    manifest_path: Path,
    control_name: str = "parcel_disjoint",
) -> dict[str, Any]:
    """Run experts, E05, E07, metrics and paired uncertainty for one control."""

    config.ensure_artifact_dirs()
    manifest = pd.read_csv(manifest_path)
    allow_overlap = control_name == "size_matched_leaky"
    control_invariant_receipt(manifest, allow_test_overlap=allow_overlap)
    source_paths = scenario_source_paths(config, scenario)
    columns = discover_model_columns(source_paths["train"])
    sentinel_requested = [*columns["context"], *columns["sentinel"]]
    alpha_requested = [*columns["context"], *columns["alphaearth"]]
    sentinel_frames = {
        split: load_control_split(source_paths, manifest, split, sentinel_requested)
        for split in SPLITS
    }
    alpha_frames = {
        split: load_control_split(source_paths, manifest, split, alpha_requested)
        for split in SPLITS
    }
    sentinel_result = fit_control_expert(
        config,
        "sentinel",
        sentinel_frames,
        columns["sentinel"],
        scenario,
        control_name,
    )
    alpha_result = fit_control_expert(
        config,
        "alphaearth",
        alpha_frames,
        columns["alphaearth"],
        scenario,
        control_name,
    )
    y_val = sentinel_result["labels"]["val"]
    y_test = sentinel_result["labels"]["test"]
    if not np.array_equal(y_val, alpha_result["labels"]["val"]) or not np.array_equal(
        y_test, alpha_result["labels"]["test"]
    ):
        raise IntegrityError("Expert targets are not aligned")
    if not sentinel_result["metadata"]["test"].equals(alpha_result["metadata"]["test"]):
        raise IntegrityError("Expert test identities are not aligned")
    sent_val = sentinel_result["probabilities"]["val"]
    alpha_val = alpha_result["probabilities"]["val"]
    sent_test = sentinel_result["probabilities"]["test"]
    alpha_test = alpha_result["probabilities"]["test"]
    selected_weight, weight_curve = select_late_weight(sent_val, alpha_val, y_val)
    late_val = normalize_probabilities(selected_weight * sent_val + (1 - selected_weight) * alpha_val)
    late_test = normalize_probabilities(selected_weight * sent_test + (1 - selected_weight) * alpha_test)
    weight_curve_path = config.table_root / f"{scenario}_{control_name}_late_fusion_validation_curve.csv"
    weight_curve.to_csv(weight_curve_path, index=False)
    contexts = {
        split: _context_from_frames(
            sentinel_frames[split],
            alpha_frames[split],
            columns["sentinel"],
            columns["alphaearth"],
            columns["context"],
        )
        for split in ("val", "test")
    }
    meta_val = build_meta_features(sent_val, alpha_val, contexts["val"], include_context=True)
    meta_test = build_meta_features(sent_test, alpha_test, contexts["test"], include_context=True)
    e05 = fit_e05_candidate_family(
        config,
        meta_val,
        meta_test,
        y_val,
        y_test,
        contexts["val"],
        scenario,
        control_name,
    )
    e07 = fit_e07_router(
        config,
        meta_val,
        meta_test,
        sent_val,
        alpha_val,
        sent_test,
        alpha_test,
        y_val,
        y_test,
        contexts["val"],
        scenario,
        control_name,
    )
    model_probabilities = {
        "Sentinel expert": sent_test,
        "AlphaEarth expert": alpha_test,
        "Global late fusion": late_test,
        "E05 selected meta-learner": e05["test_probabilities"],
        "E07 regularized router": e07["test_probabilities"],
    }
    metadata_test = sentinel_result["metadata"]["test"]
    metrics = pd.DataFrame(
        [
            _model_metrics_row(scenario, control_name, model, y_test, probabilities)
            for model, probabilities in model_probabilities.items()
        ]
    )
    metrics_path = config.table_root / f"{scenario}_{control_name}_test_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    crops = _crop_metrics_from_index_predictions(
        metadata_test, y_test, model_probabilities, scenario, control_name
    )
    crop_path = config.table_root / f"{scenario}_{control_name}_crop_metrics.csv"
    crops.to_csv(crop_path, index=False)
    prediction_paths = {}
    for model, probabilities in model_probabilities.items():
        safe_name = model.lower().replace(" ", "_").replace("-", "_")
        path = config.prediction_root / f"{scenario}_{control_name}_{safe_name}_test.npz"
        save_prediction_bundle(
            path, metadata_test, y_test, probabilities, scenario, control_name, model, config.seed
        )
        prediction_paths[model] = str(path)
    bootstrap_rows = []
    bootstrap_samples = []
    comparison_frame = metadata_test.copy()
    comparison_frame["y_true"] = y_test
    comparison_frame["pred_reference"] = sent_test.argmax(axis=1)
    for model in ("Global late fusion", "E05 selected meta-learner", "E07 regularized router"):
        comparison_frame["pred_candidate"] = model_probabilities[model].argmax(axis=1)
        summary = paired_cluster_bootstrap(
            comparison_frame,
            reference_col="pred_reference",
            candidate_col="pred_candidate",
            metric="macro_f1",
            n_bootstrap=config.n_bootstrap if config.mode == "FULL" else min(50, config.n_bootstrap),
            seed=config.seed,
            include_samples=True,
        )
        for replicate, delta in enumerate(summary.pop("samples"), start=1):
            bootstrap_samples.append(
                {
                    "scenario": scenario,
                    "control": control_name,
                    "model": model,
                    "replicate": replicate,
                    "macro_f1_delta_vs_sentinel": delta,
                }
            )
        summary.update({"scenario": scenario, "control": control_name, "model": model})
        bootstrap_rows.append(summary)
    bootstrap = pd.DataFrame(bootstrap_rows)
    bootstrap_path = config.table_root / f"{scenario}_{control_name}_cluster_bootstrap_summary.csv"
    bootstrap.to_csv(bootstrap_path, index=False)
    bootstrap_samples_frame = pd.DataFrame(bootstrap_samples)
    bootstrap_samples_path = config.table_root / f"{scenario}_{control_name}_cluster_bootstrap_samples.csv.gz"
    bootstrap_samples_frame.to_csv(bootstrap_samples_path, index=False, compression="gzip")
    reference_prediction = sent_test.argmax(axis=1)
    candidate_prediction = e05["test_probabilities"].argmax(axis=1)
    reference_correct = reference_prediction == y_test
    candidate_correct = candidate_prediction == y_test
    rescue_rows = []
    for crop_index, crop_code in enumerate(CLASS_IDS):
        mask = y_test == crop_index
        rescue_rows.append(
            {
                "scenario": scenario,
                "control": control_name,
                "crop_id": crop_code,
                "crop_name": CLASS_NAMES[crop_code],
                "crop_group": crop_group(crop_code),
                "support": int(mask.sum()),
                "rescued": int((mask & ~reference_correct & candidate_correct).sum()),
                "harmed": int((mask & reference_correct & ~candidate_correct).sum()),
                "net_rescues": int((mask & ~reference_correct & candidate_correct).sum() - (mask & reference_correct & ~candidate_correct).sum()),
            }
        )
    rescue = pd.DataFrame(rescue_rows)
    rescue_path = config.table_root / f"{scenario}_{control_name}_e05_rescue_harm.csv"
    rescue.to_csv(rescue_path, index=False)
    receipt = {
        "scenario": scenario,
        "control": control_name,
        "manifest": str(manifest_path),
        "late_fusion_sentinel_weight": selected_weight,
        "e05_selected": e05["selected_candidate"],
        "e07_selected": e07["selected_candidate"],
        "metrics": str(metrics_path),
        "crop_metrics": str(crop_path),
        "bootstrap": str(bootstrap_path),
        "bootstrap_samples": str(bootstrap_samples_path),
        "rescue_harm": str(rescue_path),
        "predictions": prediction_paths,
        "weight_curve": str(weight_curve_path),
    }
    receipt_path = config.artifact_root / f"{scenario}_{control_name}_run_receipt.json"
    save_json(receipt, receipt_path)
    receipt["receipt"] = str(receipt_path)
    return {
        "metrics": metrics,
        "crop_metrics": crops,
        "bootstrap": bootstrap,
        "rescue_harm": rescue,
        "receipt": receipt,
    }


def _receipt_safe(value: Any) -> Any:
    if isinstance(value, pd.DataFrame):
        return {"type": "DataFrame", "rows": len(value), "columns": value.columns.tolist()}
    if isinstance(value, pd.Series):
        return {"type": "Series", "size": len(value), "name": value.name}
    if isinstance(value, Mapping):
        return {str(key): _receipt_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_receipt_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (Path, np.integer, np.floating, np.ndarray)):
        return _json_default(value)
    return repr(value)


def _existing_paths(value: Any) -> list[Path]:
    paths = []
    if isinstance(value, Mapping):
        for item in value.values():
            paths.extend(_existing_paths(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            paths.extend(_existing_paths(item))
    elif isinstance(value, (str, Path)):
        try:
            candidate = Path(value)
            if candidate.exists():
                paths.append(candidate.resolve())
        except OSError:
            pass
    return paths


def run_phase(
    name: str,
    config: ExperimentConfig,
    function: Any,
    force: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run an expensive phase with an atomic receipt and a concise notebook log."""

    import contextlib
    import time
    import traceback

    config.ensure_artifact_dirs()
    store = CheckpointStore(config.checkpoint_root)
    hash_parameters = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in kwargs.items()
        if not isinstance(value, (pd.DataFrame, pd.Series, np.ndarray))
    }
    config_hash = configuration_hash(config, name, **hash_parameters)
    if not force and store.is_complete(name, config_hash):
        receipt = store.load(name)
        print(f"[SKIP] {name}: valid checkpoint {config_hash[:12]}")
        return {"status": "skipped", "checkpoint": receipt, "result": receipt.get("outputs", {})}
    log_path = config.log_root / f"{name}.log"
    started = time.time()
    print(f"[RUN ] {name} -> {log_path.relative_to(config.notebook_dir)}")
    try:
        with log_path.open("w", encoding="utf-8") as log_handle, contextlib.redirect_stdout(log_handle), contextlib.redirect_stderr(log_handle):
            print(f"phase={name}\nconfig_hash={config_hash}\nstarted_utc={datetime.now(timezone.utc).isoformat()}")
            result = function(config=config, **kwargs)
        safe_result = _receipt_safe(result)
        required_outputs = [
            path
            for path in _existing_paths(result)
            if str(path).startswith(str(config.artifact_root.resolve()))
        ]
        store.complete(name, config_hash, safe_result, required_outputs=required_outputs)
        elapsed = time.time() - started
        print(f"[DONE] {name} in {elapsed / 60:.1f} min; details in {log_path.name}")
        return {"status": "complete", "result": result, "elapsed_seconds": elapsed, "log": str(log_path)}
    except Exception:
        with log_path.open("a", encoding="utf-8") as log_handle:
            log_handle.write("\n\nFATAL ERROR\n")
            log_handle.write(traceback.format_exc())
        print(f"[FAIL] {name}; full traceback saved to {log_path}")
        raise


def display_phase_summary(phase_result: Mapping[str, Any], max_rows: int = 12) -> None:
    """Render bounded, useful outputs after a phase cell."""

    from IPython.display import display

    print("Status:", phase_result.get("status", "unknown"))
    result = phase_result.get("result", {})
    if isinstance(result, Mapping):
        for name, value in result.items():
            if isinstance(value, pd.DataFrame):
                print(f"\n{name}: {len(value):,} rows x {value.shape[1]} columns")
                display(compact_display(value, max_rows))
            elif isinstance(value, pd.Series):
                print(f"\n{name}:")
                display(value)
            elif name in {"paths", "figures", "receipt", "identity_status", "execution_level"}:
                print(f"{name}: {value}")


def _current_e05_metrics(config: ExperimentConfig) -> pd.DataFrame:
    rows = []
    root = config.canonical_output_root / "E05_contextual_meta_learner_benchmark_clean_taxonomy"
    name_map = {
        "Sentinel_std_gate": "Sentinel expert",
        "AlphaEarth_meanstd": "AlphaEarth expert",
        "LateFusion_global_val_weight": "Global late fusion",
    }
    for scenario in SCENARIOS:
        path = root / scenario / "reports" / "benchmark_summary_test.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        for row in frame.itertuples(index=False):
            raw_model = str(row.model)
            model = name_map.get(raw_model)
            if model is None and raw_model.startswith("MetaLearner_"):
                model = "E05 selected meta-learner"
            if model:
                rows.append(
                    {
                        "scenario": scenario,
                        "control": "current_split",
                        "model": model,
                        "rows": np.nan,
                        "macro_f1": float(row.macro_f1_test),
                        "accuracy": np.nan,
                    }
                )
    return pd.DataFrame(rows)


def _fusion_delta_table(metrics: pd.DataFrame, candidate: str = "E05 selected meta-learner") -> pd.DataFrame:
    pivot = metrics.pivot_table(
        index=["scenario", "control"], columns="model", values="macro_f1", aggfunc="first"
    ).reset_index()
    if {candidate, "Sentinel expert"}.issubset(pivot.columns):
        pivot["fusion_minus_sentinel"] = pivot[candidate] - pivot["Sentinel expert"]
    return pivot


def aggregate_control_results(config: ExperimentConfig) -> dict[str, Any]:
    """Aggregate saved controls; test data are never used for model selection here."""

    config.ensure_artifact_dirs()
    metric_paths = sorted(config.table_root.glob("S*_test_metrics.csv"))
    crop_paths = sorted(config.table_root.glob("S*_crop_metrics.csv"))
    bootstrap_paths = sorted(config.table_root.glob("S*_cluster_bootstrap_summary.csv"))
    if not metric_paths or not crop_paths or not bootstrap_paths:
        raise FileNotFoundError("Scenario result tables are incomplete; run chapters 12--14 first")
    controls = pd.concat([pd.read_csv(path) for path in metric_paths], ignore_index=True)
    crops = pd.concat([pd.read_csv(path) for path in crop_paths], ignore_index=True)
    bootstrap = pd.concat([pd.read_csv(path) for path in bootstrap_paths], ignore_index=True)
    current = _current_e05_metrics(config)
    all_metrics = pd.concat([current, controls], ignore_index=True)
    deltas = _fusion_delta_table(all_metrics)
    all_metrics_path = config.table_root / "all_current_and_control_metrics.csv"
    deltas_path = config.table_root / "all_fusion_deltas.csv"
    crop_path = config.table_root / "all_control_crop_metrics.csv"
    bootstrap_path = config.table_root / "all_control_bootstrap_summary.csv"
    all_metrics.to_csv(all_metrics_path, index=False)
    deltas.to_csv(deltas_path, index=False)
    crops.to_csv(crop_path, index=False)
    bootstrap.to_csv(bootstrap_path, index=False)
    figures = []
    figures.extend(plot_current_vs_control(deltas, config.figure_root / "current_vs_parcel_disjoint_e05_gain"))
    crop_deltas = crop_gain_table(crops)
    crop_delta_path = config.table_root / "all_control_crop_gains.csv"
    crop_deltas.to_csv(crop_delta_path, index=False)
    figures.extend(plot_crop_group_gains(crop_deltas, config.figure_root / "permanent_vs_annual_e05_gain"))
    figures.extend(plot_per_crop_gains(crop_deltas, config.figure_root / "per_crop_parcel_disjoint_e05_gain"))
    decisions = evaluate_saved_decisions(deltas, crop_deltas, bootstrap)
    decision_path = config.artifact_root / "decision_rules.json"
    save_json(decisions, decision_path)
    return {
        "metrics": all_metrics,
        "deltas": deltas,
        "crop_gains": crop_deltas,
        "bootstrap": bootstrap,
        "decisions": decisions,
        "paths": {
            "metrics": str(all_metrics_path),
            "deltas": str(deltas_path),
            "crop_metrics": str(crop_path),
            "crop_gains": str(crop_delta_path),
            "bootstrap": str(bootstrap_path),
            "decisions": str(decision_path),
        },
        "figures": [str(path) for path in figures],
    }


def crop_gain_table(crops: pd.DataFrame) -> pd.DataFrame:
    pivot = crops.pivot_table(
        index=["scenario", "control", "crop_id", "crop_name", "crop_group", "support_rows", "support_parcels"],
        columns="model",
        values="f1",
        aggfunc="first",
    ).reset_index()
    if not {"E05 selected meta-learner", "Sentinel expert"}.issubset(pivot.columns):
        raise IntegrityError("Crop gain table requires aligned E05 and Sentinel crop F1")
    pivot["e05_minus_sentinel"] = pivot["E05 selected meta-learner"] - pivot["Sentinel expert"]
    return pivot


def plot_current_vs_control(deltas: pd.DataFrame, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    frame = deltas.loc[deltas["control"].isin(["current_split", "parcel_disjoint", "size_matched_leaky"])].copy()
    labels = frame["scenario"].str.replace("_", " ") + "\n" + frame["control"].str.replace("_", " ")
    colors = frame["control"].map(
        {"current_split": "#9CA3AF", "parcel_disjoint": "#2563EB", "size_matched_leaky": "#F59E0B"}
    )
    figure, axis = plt.subplots(figsize=(12, 5.8))
    axis.bar(labels, frame["fusion_minus_sentinel"], color=colors)
    axis.axhline(0, color="#111827", linewidth=1)
    axis.set_ylabel("Macro-F1 gain over Sentinel")
    axis.set_title("E05 selected fusion: current split versus parcel-disjoint controls")
    axis.tick_params(axis="x", rotation=28)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    paths = _save_figure_pair(figure, stem)
    plt.close(figure)
    return paths


def plot_crop_group_gains(crop_gains: pd.DataFrame, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    frame = (
        crop_gains.groupby(["scenario", "control", "crop_group"], observed=True)["e05_minus_sentinel"]
        .mean()
        .reset_index()
    )
    labels = sorted(frame["scenario"].unique())
    controls = ["parcel_disjoint", "size_matched_leaky"]
    groups = ["annual", "permanent"]
    figure, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels), 5), sharey=True)
    if len(labels) == 1:
        axes = [axes]
    width = 0.35
    for axis, scenario in zip(axes, labels):
        scenario_frame = frame.loc[frame["scenario"] == scenario]
        for index, control in enumerate(controls):
            values = []
            for group in groups:
                match = scenario_frame.loc[
                    (scenario_frame["control"] == control) & (scenario_frame["crop_group"] == group),
                    "e05_minus_sentinel",
                ]
                values.append(float(match.iloc[0]) if not match.empty else np.nan)
            axis.bar(np.arange(len(groups)) + (index - 0.5) * width, values, width, label=control.replace("_", " "))
        axis.axhline(0, color="#111827", linewidth=1)
        axis.set_xticks(range(len(groups)), ["Annual crops", "Grapes\n(only permanent class)"])
        axis.set_title(scenario.replace("_", " "))
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean per-class F1 gain over Sentinel")
    axes[-1].legend(fontsize=8)
    figure.suptitle("Fusion gains by crop lifecycle group")
    figure.tight_layout()
    paths = _save_figure_pair(figure, stem)
    plt.close(figure)
    return paths


def plot_per_crop_gains(crop_gains: pd.DataFrame, stem: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    frame = crop_gains.loc[crop_gains["control"] == "parcel_disjoint"].copy()
    scenarios = sorted(frame["scenario"].unique())
    figure, axes = plt.subplots(1, len(scenarios), figsize=(6 * len(scenarios), 6), sharey=True)
    if len(scenarios) == 1:
        axes = [axes]
    for axis, scenario in zip(axes, scenarios):
        subset = frame.loc[frame["scenario"] == scenario].sort_values("e05_minus_sentinel")
        colors = subset["crop_group"].map({"annual": "#2563EB", "permanent": "#F59E0B"})
        axis.barh(subset["crop_name"], subset["e05_minus_sentinel"], color=colors)
        axis.axvline(0, color="#111827", linewidth=1)
        axis.set_title(scenario.replace("_", " "))
        axis.grid(axis="x", alpha=0.25)
    axes[0].set_xlabel("F1 gain over Sentinel")
    figure.suptitle("Parcel-disjoint E05 gain for each crop")
    figure.tight_layout()
    paths = _save_figure_pair(figure, stem)
    plt.close(figure)
    return paths


def evaluate_saved_decisions(
    deltas: pd.DataFrame,
    crop_gains: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> dict[str, Any]:
    decisions = {}
    for scenario in SCENARIOS:
        disjoint = deltas.loc[
            (deltas["scenario"] == scenario) & (deltas["control"] == "parcel_disjoint")
        ]
        current = deltas.loc[
            (deltas["scenario"] == scenario) & (deltas["control"] == "current_split")
        ]
        boot = bootstrap.loc[
            (bootstrap["scenario"] == scenario)
            & (bootstrap["control"] == "parcel_disjoint")
            & (bootstrap["model"] == "E05 selected meta-learner")
        ]
        crops = crop_gains.loc[
            (crop_gains["scenario"] == scenario) & (crop_gains["control"] == "parcel_disjoint")
        ]
        if disjoint.empty or current.empty or boot.empty or crops.empty:
            continue
        grapes = crops.loc[crops["crop_group"] == "permanent", "e05_minus_sentinel"]
        annual = crops.loc[crops["crop_group"] == "annual", "e05_minus_sentinel"]
        matched = deltas.loc[
            (deltas["scenario"] == scenario) & (deltas["control"] == "size_matched_leaky")
        ]
        matched_delta = (
            float(matched.iloc[0]["fusion_minus_sentinel"])
            if not matched.empty
            else float(disjoint.iloc[0]["fusion_minus_sentinel"])
        )
        decisions[scenario] = evaluate_decision_rules(
            disjoint_delta=float(disjoint.iloc[0]["fusion_minus_sentinel"]),
            disjoint_ci=(float(boot.iloc[0]["ci_low"]), float(boot.iloc[0]["ci_high"])),
            current_delta=float(current.iloc[0]["fusion_minus_sentinel"]),
            grapes_delta=float(grapes.mean()),
            annual_delta=float(annual.mean()),
            matched_delta=matched_delta,
        )
    return decisions


def artifact_inventory(config: ExperimentConfig) -> pd.DataFrame:
    rows = []
    for path in sorted(config.artifact_root.rglob("*")):
        if path.is_file():
            rows.append(
                {
                    "artifact": str(path.relative_to(config.notebook_dir)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return pd.DataFrame(rows)


def write_executive_summary(config: ExperimentConfig) -> dict[str, Any]:
    decisions_path = config.artifact_root / "decision_rules.json"
    if not decisions_path.is_file():
        raise FileNotFoundError(decisions_path)
    decisions = json.loads(decisions_path.read_text(encoding="utf-8"))
    inventory = artifact_inventory(config)
    inventory_path = config.artifact_root / "ARTIFACT_INVENTORY.csv"
    inventory.to_csv(inventory_path, index=False)
    lines = [
        "# Parcel-disjoint leakage control",
        "",
        f"Execution mode: **{config.mode}**. Seed: **{config.seed}**. Cluster bootstrap replicates: **{config.n_bootstrap}**.",
        "",
        "## Evidence-bounded conclusions",
        "",
    ]
    for scenario, decision in decisions.items():
        lines.extend([f"### {scenario}", "", decision["interpretation"], ""])
    lines.extend(
        [
            "## Claims not supported",
            "",
            "- This experiment does not identify a causal effect of leakage.",
            "- Numeric ID overlap is interpreted physically only alongside the coordinate-consistency audit.",
            "- Grapes are the only permanent class represented, so results cannot be generalized to all permanent crops.",
            "- Training variability across random seeds is measured separately, not by this control.",
        ]
    )
    report_dir = config.artifact_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = report_dir / "EXECUTIVE_SUMMARY.md"
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    return {
        "summary_path": str(summary_path),
        "inventory_path": str(inventory_path),
        "inventory": inventory,
        "decisions": decisions,
    }
