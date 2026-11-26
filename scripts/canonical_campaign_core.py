from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

from scripts.canonical_campaign_manifest import (
    AMBIGUOUS_CLASS_IDS,
    E16_FRACTIONS,
    E16_SEEDS,
    SCENARIO_KEYS,
    CampaignStep,
)


SCENARIO_DIRECTORIES = {
    "S1_Regional": "Escenario_1_Regional",
    "S2_Spatial": "Escenario_2_Spatial",
    "S3_Temporal": "Escenario_3_Temporal",
}
SPLITS = ("train", "val", "test")
REQUIRED_BASE_COLUMNS = ("parcel_id", "year", "label_original_meta_sent")


class CampaignIntegrityError(RuntimeError):
    pass


STEP_TRANSITIONS = {
    "PENDING": {"RUNNING", "SKIPPED"},
    "RUNNING": {"VALIDATING", "FAILED"},
    "VALIDATING": {"COMPLETED", "FAILED"},
    "FAILED": {"PENDING", "RUNNING"},
    "COMPLETED": set(),
    "SKIPPED": set(),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def create_campaign_state(
    workspace_root: Path,
    campaign_id: str,
    step_keys: Iterable[str],
) -> dict[str, object]:
    state_path = (
        workspace_root
        / "output"
        / "canonical_campaigns"
        / campaign_id
        / "campaign_state.json"
    )
    state: dict[str, object] = {
        "campaign_id": campaign_id,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "archive_completed": False,
        "status": "PENDING",
        "steps": {
            key: {
                "status": "PENDING",
                "attempts": 0,
                "started_at": None,
                "completed_at": None,
                "validation": None,
                "message": None,
            }
            for key in step_keys
        },
        "_state_path": str(state_path),
    }
    atomic_write_json(state_path, _serializable_state(state))
    return state


def _serializable_state(state: Mapping[str, object]) -> dict[str, object]:
    return {key: value for key, value in state.items() if not key.startswith("_")}


def save_campaign_state(state: dict[str, object]) -> None:
    state["updated_at"] = utc_now()
    state_path = Path(str(state["_state_path"]))
    atomic_write_json(state_path, _serializable_state(state))


def load_campaign_state(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        state = json.load(handle)
    state["_state_path"] = str(path)
    return state


def transition_step(
    state: dict[str, object],
    step_key: str,
    new_status: str,
    *,
    message: str | None = None,
    validation: Mapping[str, object] | None = None,
) -> None:
    steps = state.get("steps")
    if not isinstance(steps, dict) or step_key not in steps:
        raise CampaignIntegrityError(f"Unknown campaign step: {step_key}")
    step = steps[step_key]
    if not isinstance(step, dict):
        raise CampaignIntegrityError(f"Malformed campaign step: {step_key}")

    old_status = str(step.get("status"))
    allowed = STEP_TRANSITIONS.get(old_status, set())
    if new_status not in allowed:
        raise CampaignIntegrityError(
            f"Illegal step transition for {step_key}: {old_status} -> {new_status}"
        )

    now = utc_now()
    step["status"] = new_status
    if new_status == "RUNNING":
        step["attempts"] = int(step.get("attempts", 0)) + 1
        step["started_at"] = now
        step["completed_at"] = None
        step["validation"] = None
    elif new_status == "COMPLETED":
        step["completed_at"] = now
        step["validation"] = dict(validation or {})
    elif new_status == "FAILED":
        step["completed_at"] = now
    elif new_status == "PENDING":
        step["started_at"] = None
        step["completed_at"] = None
        step["validation"] = None
    if message is not None:
        step["message"] = message
    save_campaign_state(state)


def recover_interrupted_steps(
    workspace_root: Path,
    state: dict[str, object],
    experiment_names: Mapping[str, str],
) -> list[str]:
    recovered: list[str] = []
    steps = state.get("steps")
    if not isinstance(steps, dict):
        raise CampaignIntegrityError("Malformed campaign state: steps is not a mapping")

    for step_key, step in steps.items():
        if not isinstance(step, dict) or step.get("status") not in {
            "RUNNING",
            "VALIDATING",
            "FAILED",
        }:
            continue
        experiment_name = experiment_names.get(str(step_key))
        if experiment_name:
            output_dir = (
                workspace_root / "output" / "experiments" / experiment_name
            )
            if output_dir.exists():
                attempt = int(step.get("attempts", 0))
                quarantine = (
                    workspace_root
                    / "output"
                    / "canonical_campaigns"
                    / str(state["campaign_id"])
                    / "quarantine"
                    / str(step_key)
                    / f"attempt_{attempt:02d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                )
                quarantine.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(output_dir), str(quarantine))
        step["status"] = "PENDING"
        step["started_at"] = None
        step["completed_at"] = None
        step["validation"] = None
        step["message"] = "Recovered after an interrupted campaign process."
        recovered.append(str(step_key))

    if recovered:
        save_campaign_state(state)
    return recovered


def archive_experiment_tree(workspace_root: Path, state: dict[str, object]) -> Path:
    campaign_id = str(state["campaign_id"])
    archive_root = (
        workspace_root
        / "output"
        / "archive"
        / f"pre_{campaign_id}"
    ).resolve()
    source = (workspace_root / "output" / "experiments").resolve()
    expected_source = (workspace_root.resolve() / "output" / "experiments").resolve()
    target = archive_root / "experiments"

    if source != expected_source:
        raise CampaignIntegrityError(f"Unsafe experiment archive source: {source}")
    if bool(state.get("archive_completed")):
        return target
    if target.exists():
        raise CampaignIntegrityError(
            f"Archive target already exists but state is incomplete: {target}"
        )

    archive_root.mkdir(parents=True, exist_ok=True)
    source.parent.mkdir(parents=True, exist_ok=True)
    if source.exists():
        try:
            source.replace(target)
        except OSError:
            shutil.move(str(source), str(target))
    else:
        target.mkdir(parents=True)
    source.mkdir(parents=True, exist_ok=True)

    state["archive_completed"] = True
    state["archive_path"] = str(target)
    save_campaign_state(state)
    return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_header(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        try:
            return next(csv.reader(handle))
        except StopIteration as exc:
            raise CampaignIntegrityError(f"Empty canonical input: {path}") from exc


def _validate_schema(path: Path, header: list[str]) -> None:
    missing = sorted(set(REQUIRED_BASE_COLUMNS) - set(header))
    if missing:
        raise CampaignIntegrityError(f"Missing required columns in {path}: {missing}")

    alpha_mean = [name for name in header if name.startswith("A") and name.endswith("_mean_vec_alph")]
    alpha_std = [name for name in header if name.startswith("A") and name.endswith("_std_vec_alph")]
    sentinel_mean = [name for name in header if name.endswith("_mean_vec_sent")]
    sentinel_std = [name for name in header if name.endswith("_std_vec_sent")]
    if len(alpha_mean) != 64 or len(alpha_std) != 64:
        raise CampaignIntegrityError(
            f"Expected 64 AlphaEarth mean and STD columns in {path}; "
            f"found {len(alpha_mean)} and {len(alpha_std)}"
        )
    if not sentinel_mean or not sentinel_std:
        raise CampaignIntegrityError(f"Missing Sentinel mean/STD descriptors in {path}")


def _read_identity_rows(path: Path):
    try:
        import polars as pl
    except ImportError:
        pl = None

    if pl is not None:
        frame = (
            pl.scan_csv(path)
            .select(
                pl.col("parcel_id").cast(pl.Utf8),
                pl.col("year").cast(pl.Int64),
                pl.col("label_original_meta_sent").cast(pl.Int64),
            )
            .collect(engine="streaming")
        )
        return frame

    rows: list[tuple[str, int, int]] = []
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(
                (
                    str(row["parcel_id"]),
                    int(float(row["year"])),
                    int(float(row["label_original_meta_sent"])),
                )
            )
    return rows


def _identity_summary(frame):
    if isinstance(frame, list):
        from collections import Counter

        keys = [(parcel, year) for parcel, year, _ in frame]
        return (
            len(frame),
            {class_id for _, _, class_id in frame},
            set(keys),
            len(keys) - len(set(keys)),
            dict(Counter(class_id for _, _, class_id in frame)),
        )

    class_ids = set(frame["label_original_meta_sent"].unique().to_list())
    unique_keys = frame.select("parcel_id", "year").unique()
    duplicate_count = frame.height - unique_keys.height
    counts = {
        int(row["label_original_meta_sent"]): int(row["len"])
        for row in frame.group_by("label_original_meta_sent").len().iter_rows(named=True)
    }
    return (
        frame.height,
        {int(x) for x in class_ids},
        unique_keys,
        duplicate_count,
        counts,
    )


def _overlap_count(left, right) -> int:
    if isinstance(left, set):
        return len(left & right)
    return left.join(right, on=["parcel_id", "year"], how="inner").height


def preflight_dataset(
    workspace_root: Path,
    expected_classes: Iterable[int],
    forbidden_classes: Iterable[int] = AMBIGUOUS_CLASS_IDS,
) -> dict[str, object]:
    data_root = workspace_root / "data" / "02_processed_v3_clean_taxonomy"
    expected = {int(value) for value in expected_classes}
    forbidden = {int(value) for value in forbidden_classes}
    files: list[dict[str, object]] = []
    overlap_counts: dict[str, dict[str, int]] = {}
    observed_all: set[int] = set()

    for scenario_key in SCENARIO_KEYS:
        split_keys: dict[str, object] = {}
        scenario_classes: set[int] = set()
        for split in SPLITS:
            path = (
                data_root
                / SCENARIO_DIRECTORIES[scenario_key]
                / f"{split}_fused_clean.csv.gz"
            )
            if not path.is_file():
                raise CampaignIntegrityError(f"Missing canonical input: {path}")
            header = _read_header(path)
            _validate_schema(path, header)
            frame = _read_identity_rows(path)
            row_count, class_ids, keys, duplicate_count, class_counts = _identity_summary(frame)
            if row_count <= 0:
                raise CampaignIntegrityError(f"Empty canonical input: {path}")
            if duplicate_count:
                raise CampaignIntegrityError(
                    f"Duplicate parcel_id+year rows inside {scenario_key}/{split}: "
                    f"{duplicate_count}"
                )
            ambiguous = class_ids & forbidden
            if ambiguous:
                raise CampaignIntegrityError(
                    f"Forbidden ambiguous class IDs in {scenario_key}/{split}: "
                    f"{sorted(ambiguous)}"
                )
            if split == "train":
                selected_top10 = {
                    class_id
                    for class_id, _ in sorted(
                        class_counts.items(), key=lambda item: (-item[1], item[0])
                    )[:10]
                }
                if selected_top10 != expected:
                    raise CampaignIntegrityError(
                        f"Top-10 taxonomy mismatch in {scenario_key}/train: "
                        f"expected={sorted(expected)}, observed={sorted(selected_top10)}"
                    )
            split_keys[split] = keys
            scenario_classes.update(class_ids)
            observed_all.update(class_ids)
            schema_hash = hashlib.sha256(
                "\n".join(header).encode("utf-8")
            ).hexdigest()
            files.append(
                {
                    "scenario": scenario_key,
                    "split": split,
                    "path": str(path.relative_to(workspace_root)),
                    "bytes": path.stat().st_size,
                    "rows": row_count,
                    "columns": len(header),
                    "schema_sha256": schema_hash,
                    "sha256": _sha256(path),
                    "class_ids": sorted(class_ids),
                }
            )

        missing_classes = expected - scenario_classes
        if missing_classes:
            raise CampaignIntegrityError(
                f"Expected class IDs absent from {scenario_key}: {sorted(missing_classes)}"
            )
        scenario_overlap = {
            "train_val": _overlap_count(split_keys["train"], split_keys["val"]),
            "train_test": _overlap_count(split_keys["train"], split_keys["test"]),
            "val_test": _overlap_count(split_keys["val"], split_keys["test"]),
        }
        if any(scenario_overlap.values()):
            raise CampaignIntegrityError(
                f"parcel_id+year overlap in {scenario_key}: {scenario_overlap}"
            )
        overlap_counts[scenario_key] = scenario_overlap

    return {
        "generated_at": utc_now(),
        "data_root": str(data_root.relative_to(workspace_root)),
        "class_ids": sorted(expected),
        "observed_class_ids": sorted(observed_all),
        "forbidden_class_ids": sorted(forbidden),
        "files": files,
        "overlap_counts": overlap_counts,
    }


def _is_bounded_metric_column(name: str) -> bool:
    lowered = name.lower()
    return (
        "f1" in lowered
        or "accuracy" in lowered
        or "kappa" in lowered
        or lowered.endswith("_ece")
        or lowered == "ece"
    )


def _validate_csv_metrics(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise CampaignIntegrityError(f"CSV has no header: {path}")
        row_count = 0
        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            for column, raw_value in row.items():
                if not column or not _is_bounded_metric_column(column):
                    continue
                value_text = (raw_value or "").strip()
                if not value_text:
                    continue
                try:
                    value = float(value_text)
                except ValueError as exc:
                    raise CampaignIntegrityError(
                        f"Non-numeric metric {column}={value_text!r} "
                        f"in {path}:{row_number}"
                    ) from exc
                lowered = column.lower()
                signed = (
                    "gain" in lowered
                    or "delta" in lowered
                    or "difference" in lowered
                    or "drop" in lowered
                    or "kappa" in lowered
                )
                lower_bound = -1.0 if signed else 0.0
                if (
                    not math.isfinite(value)
                    or not lower_bound <= value <= 1.0
                ):
                    raise CampaignIntegrityError(
                        f"Metric outside [{lower_bound},1] in {path}:{row_number}: "
                        f"{column}={value}"
                    )
    if row_count == 0:
        raise CampaignIntegrityError(f"CSV has no data rows: {path}")
    return row_count


def validate_e16_completeness(
    metrics_path: Path,
    fractions: Iterable[float] = E16_FRACTIONS,
    seeds: Iterable[int] = E16_SEEDS,
) -> dict[str, object]:
    fraction_values = tuple(float(value) for value in fractions)
    seed_values = tuple(int(value) for value in seeds)
    expected_models = {
        "Sentinel-only",
        "AlphaEarth-only",
        "Late fusion",
        "E07 router",
    }
    expected = {
        (round(float(fraction), 9), int(seed), model)
        for fraction in fraction_values
        for seed in seed_values
        for model in expected_models
    }
    observed: set[tuple[float, int, str]] = set()
    row_count = 0
    with metrics_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"train_fraction_requested", "seed", "model"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise CampaignIntegrityError(
                f"E16 metrics missing columns {sorted(missing)}: {metrics_path}"
            )
        for row in reader:
            row_count += 1
            observed.add(
                (
                    round(float(row["train_fraction_requested"]), 9),
                    int(row["seed"]),
                    row["model"].strip(),
                )
            )
    missing_combinations = expected - observed
    unexpected_combinations = observed - expected
    if missing_combinations or unexpected_combinations or row_count != len(expected):
        raise CampaignIntegrityError(
            "E16 metrics incomplete or duplicated: "
            f"expected_rows={len(expected)}, rows={row_count}, "
            f"missing={len(missing_combinations)}, "
            f"unexpected={len(unexpected_combinations)}"
        )
    return {
        "rows": row_count,
        "combinations": len(observed),
        "fractions": len(fraction_values),
        "seeds": len(seed_values),
        "models": len(expected_models),
    }


def validate_step_artifacts(
    workspace_root: Path,
    step: CampaignStep,
) -> dict[str, object]:
    experiment_root = (
        workspace_root / "output" / "experiments" / step.experiment_name
    )
    if not experiment_root.is_dir():
        raise CampaignIntegrityError(
            f"Missing experiment output directory for {step.key}: {experiment_root}"
        )

    checked_files: list[str] = []
    csv_files_checked = 0
    csv_rows_checked = 0
    for scenario_key in SCENARIO_KEYS:
        scenario_root = experiment_root / scenario_key
        if not scenario_root.is_dir():
            raise CampaignIntegrityError(
                f"Missing scenario output for {step.key}/{scenario_key}: "
                f"{scenario_root}"
            )
        for pattern in step.required_report_globs:
            matches = sorted(scenario_root.rglob(pattern))
            if not matches:
                raise CampaignIntegrityError(
                    f"Missing required artifact for {step.key}/{scenario_key}: "
                    f"{pattern}"
                )
            for path in matches:
                if not path.is_file() or path.stat().st_size == 0:
                    raise CampaignIntegrityError(f"Empty required artifact: {path}")
                checked_files.append(str(path.relative_to(workspace_root)))
                if path.suffix.lower() == ".csv":
                    csv_rows_checked += _validate_csv_metrics(path)
                    csv_files_checked += 1

        if step.key == "E16":
            validate_e16_completeness(
                scenario_root / "reports" / "e16_label_efficiency_metrics.csv"
            )

    prediction_validation = None
    if step.key == "E05":
        prediction_validation = _validate_e05_predictions(experiment_root)
    elif step.key == "E07":
        prediction_validation = _validate_e07_predictions(experiment_root)

    return {
        "ok": True,
        "experiment": step.experiment_name,
        "files_checked": len(checked_files),
        "csv_files_checked": csv_files_checked,
        "csv_rows_checked": csv_rows_checked,
        "artifacts": checked_files,
        "prediction_validation": prediction_validation,
    }


def validate_probability_csv(
    path: Path,
    *,
    probability_prefix: str,
    expected_probability_count: int = 10,
) -> dict[str, object]:
    if not path.is_file():
        raise CampaignIntegrityError(f"Missing prediction CSV: {path}")
    label_digest = hashlib.sha256()
    row_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        probability_columns = [
            field for field in fields if field.startswith(probability_prefix)
        ]
        if len(probability_columns) != expected_probability_count:
            raise CampaignIntegrityError(
                f"Expected {expected_probability_count} probability columns "
                f"with prefix {probability_prefix!r} in {path}; "
                f"found {len(probability_columns)}"
            )
        if "true_label" not in fields:
            raise CampaignIntegrityError(f"Missing true_label in {path}")
        for row_number, row in enumerate(reader, start=2):
            row_count += 1
            label = int(row["true_label"])
            if not 0 <= label < expected_probability_count:
                raise CampaignIntegrityError(
                    f"Invalid true_label={label} in {path}:{row_number}"
                )
            label_digest.update(f"{label}\n".encode())
            values = [float(row[column]) for column in probability_columns]
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
                raise CampaignIntegrityError(
                    f"Invalid probability in {path}:{row_number}"
                )
            if abs(sum(values) - 1.0) > 5e-3:
                raise CampaignIntegrityError(
                    f"Probabilities do not sum to one in {path}:{row_number}"
                )
    if row_count == 0:
        raise CampaignIntegrityError(f"Prediction CSV has no rows: {path}")
    return {
        "rows": row_count,
        "true_label_sha256": label_digest.hexdigest(),
        "probability_columns": probability_columns,
    }


def _label_only_csv(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise CampaignIntegrityError(f"Missing prediction CSV: {path}")
    digest = hashlib.sha256()
    rows = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "true_label" not in (reader.fieldnames or []):
            raise CampaignIntegrityError(f"Missing true_label in {path}")
        for row in reader:
            rows += 1
            digest.update(f"{int(row['true_label'])}\n".encode())
    if not rows:
        raise CampaignIntegrityError(f"Prediction CSV has no rows: {path}")
    return {"rows": rows, "true_label_sha256": digest.hexdigest()}


def _assert_prediction_alignment(
    reference: Mapping[str, object],
    candidate: Mapping[str, object],
    context: str,
) -> None:
    if (
        reference["rows"] != candidate["rows"]
        or reference["true_label_sha256"] != candidate["true_label_sha256"]
    ):
        raise CampaignIntegrityError(f"Prediction row/label misalignment: {context}")


def _validate_e05_predictions(experiment_root: Path) -> dict[str, object]:
    result: dict[str, object] = {}
    for scenario_key in SCENARIO_KEYS:
        root = experiment_root / scenario_key / "predictions"
        sentinel = {}
        alpha = {}
        for split in ("val", "test"):
            sentinel[split] = validate_probability_csv(
                root / f"preds_sentinel_{split}.csv",
                probability_prefix="prob_sentinel_class_",
            )
            alpha[split] = validate_probability_csv(
                root / f"preds_alpha_{split}.csv",
                probability_prefix="prob_alpha_class_",
            )
            _assert_prediction_alignment(
                sentinel[split], alpha[split], f"{scenario_key}/{split}"
            )
        meta = validate_probability_csv(
            root / "preds_meta_fusion_test.csv",
            probability_prefix="prob_meta_class_",
        )
        late = _label_only_csv(root / "preds_late_fusion_test.csv")
        _assert_prediction_alignment(sentinel["test"], meta, f"{scenario_key}/meta")
        _assert_prediction_alignment(sentinel["test"], late, f"{scenario_key}/late")
        result[scenario_key] = {
            "val_rows": sentinel["val"]["rows"],
            "test_rows": sentinel["test"]["rows"],
        }
    return result


def _validate_e07_predictions(experiment_root: Path) -> dict[str, object]:
    try:
        import numpy as np
    except ImportError as exc:
        raise CampaignIntegrityError(
            "NumPy is required to validate E07 canonical probabilities."
        ) from exc
    result: dict[str, object] = {}
    for scenario_key in SCENARIO_KEYS:
        path = (
            experiment_root
            / scenario_key
            / "predictions"
            / "e07_selected_test_probabilities.npz"
        )
        if not path.is_file():
            raise CampaignIntegrityError(f"Missing E07 probability bundle: {path}")
        with np.load(path) as bundle:
            required = {
                "y_true",
                "sentinel",
                "alphaearth",
                "selected_router",
                "alpha_gate",
            }
            missing = required - set(bundle.files)
            if missing:
                raise CampaignIntegrityError(
                    f"E07 probability bundle missing {sorted(missing)}: {path}"
                )
            y_true = bundle["y_true"]
            rows = len(y_true)
            for name in ("sentinel", "alphaearth", "selected_router"):
                probabilities = bundle[name]
                if probabilities.shape != (rows, 10):
                    raise CampaignIntegrityError(
                        f"Invalid {name} shape in {path}: {probabilities.shape}"
                    )
                if not np.isfinite(probabilities).all():
                    raise CampaignIntegrityError(f"Non-finite {name} values in {path}")
                if not np.allclose(probabilities.sum(axis=1), 1.0, atol=5e-3):
                    raise CampaignIntegrityError(
                        f"{name} probabilities do not sum to one in {path}"
                    )
            gate = bundle["alpha_gate"]
            if gate.shape != (rows,) or not np.isfinite(gate).all():
                raise CampaignIntegrityError(f"Invalid alpha_gate in {path}")
            if (gate < 0).any() or (gate > 1).any():
                raise CampaignIntegrityError(f"alpha_gate outside [0,1] in {path}")
            result[scenario_key] = {"test_rows": rows}
    return result


def prune_noncanonical_predictions(
    workspace_root: Path,
    step: CampaignStep,
) -> dict[str, object]:
    if step.canonical_predictions:
        return {"removed_files": 0, "removed_bytes": 0}
    root = workspace_root / "output" / "experiments" / step.experiment_name
    removed_files = 0
    removed_bytes = 0
    for directory in sorted(root.rglob("predictions"), reverse=True):
        if not directory.is_dir():
            continue
        files = [path for path in directory.rglob("*") if path.is_file()]
        removed_files += len(files)
        removed_bytes += sum(path.stat().st_size for path in files)
        shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)
        marker = directory / "README_predictions_pruned.txt"
        marker.write_text(
            "Non-canonical row-level predictions were removed after successful "
            "artifact validation. Metrics and analytical reports are retained.\n",
            encoding="utf-8",
        )
    return {"removed_files": removed_files, "removed_bytes": removed_bytes}
