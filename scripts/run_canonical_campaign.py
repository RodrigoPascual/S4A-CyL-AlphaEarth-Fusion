from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import platform
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.canonical_campaign_core import (  # noqa: E402
    CampaignIntegrityError,
    archive_experiment_tree,
    atomic_write_json,
    create_campaign_state,
    load_campaign_state,
    preflight_dataset,
    prune_noncanonical_predictions,
    recover_interrupted_steps,
    save_campaign_state,
    transition_step,
    validate_step_artifacts,
)
from scripts.canonical_campaign_manifest import (  # noqa: E402
    AMBIGUOUS_CLASS_IDS,
    CANONICAL_STEPS,
    EXPECTED_CLASS_IDS,
)
from scripts.consolidate_canonical_campaign import consolidate_campaign  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def campaign_configuration() -> dict[str, object]:
    steps = []
    for step in CANONICAL_STEPS:
        notebook = WORKSPACE_ROOT / step.notebook
        steps.append(
            {
                **dataclasses.asdict(step),
                "notebook_sha256": _sha256(notebook) if notebook.is_file() else None,
            }
        )
    implementation_files = sorted(
        [
            *WORKSPACE_ROOT.glob("scripts/run_e*.py"),
            WORKSPACE_ROOT / "scripts" / "canonical_campaign_core.py",
            WORKSPACE_ROOT / "scripts" / "canonical_campaign_manifest.py",
            WORKSPACE_ROOT / "scripts" / "consolidate_canonical_campaign.py",
            WORKSPACE_ROOT / "scripts" / "run_canonical_campaign.py",
        ]
    )
    return {
        "schema_version": 1,
        "expected_class_ids": list(EXPECTED_CLASS_IDS),
        "forbidden_ambiguous_class_ids": list(AMBIGUOUS_CLASS_IDS),
        "steps": steps,
        "implementation_files": [
            {
                "path": str(path.relative_to(WORKSPACE_ROOT)),
                "sha256": _sha256(path),
            }
            for path in implementation_files
            if path.is_file()
        ],
    }


ORCHESTRATOR_FILES = {
    "scripts/canonical_campaign_core.py",
    "scripts/canonical_campaign_manifest.py",
    "scripts/consolidate_canonical_campaign.py",
    "scripts/run_canonical_campaign.py",
}


def scientific_configuration_projection(
    configuration: dict[str, object],
) -> dict[str, object]:
    """Return only settings and code that can alter scientific results."""
    projected = dict(configuration)
    implementation_files = configuration.get("implementation_files", [])
    projected["implementation_files"] = sorted(
        (
            dict(item)
            for item in implementation_files
            if isinstance(item, dict)
            and item.get("path") not in ORCHESTRATOR_FILES
        ),
        key=lambda item: str(item.get("path")),
    )
    return projected


def _accept_orchestrator_hotfix(
    state: dict[str, object],
    campaign_root: Path,
    saved_configuration: dict[str, object],
    current_configuration: dict[str, object],
    current_configuration_hash: str,
) -> None:
    if scientific_configuration_projection(
        saved_configuration
    ) != scientific_configuration_projection(current_configuration):
        raise CampaignIntegrityError(
            "Scientific campaign configuration changed since the interrupted run."
        )

    previous_hash = str(state.get("configuration_sha256"))
    amendment = {
        "accepted_at": datetime.now().astimezone().isoformat(),
        "reason": (
            "Orchestrator/validation-only hotfix; notebooks, experiment settings "
            "and scientific run_e*.py implementations are unchanged."
        ),
        "previous_configuration_sha256": previous_hash,
        "current_configuration_sha256": current_configuration_hash,
    }
    amendments = campaign_root / "amendments"
    atomic_write_json(
        amendments
        / f"orchestrator_hotfix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        amendment,
    )
    initial = campaign_root / "campaign_configuration.initial.json"
    current_path = campaign_root / "campaign_configuration.json"
    if not initial.exists() and current_path.exists():
        shutil.copy2(current_path, initial)
    atomic_write_json(current_path, current_configuration)
    state["configuration_sha256"] = current_configuration_hash
    state.setdefault("amendments", []).append(amendment)
    save_campaign_state(state)
    print(
        "RESUME | accepted an audited orchestrator-only hotfix; scientific "
        "configuration is unchanged."
    )


def environment_diagnostics() -> dict[str, object]:
    diagnostics: dict[str, object] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version,
        "python_executable": sys.executable,
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "disk": {},
    }
    usage = shutil.disk_usage(WORKSPACE_ROOT)
    diagnostics["disk"] = {
        "total_bytes": usage.total,
        "used_bytes": usage.used,
        "free_bytes": usage.free,
    }
    try:
        import torch

        diagnostics["torch"] = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:
        diagnostics["torch"] = {"error": repr(exc)}
    return diagnostics


def validate_runtime_environment(diagnostics: dict[str, object]) -> None:
    if diagnostics.get("conda_default_env") != "dl_final":
        raise CampaignIntegrityError(
            "Activate the dl_final Conda environment before starting the campaign."
        )
    torch_info = diagnostics.get("torch", {})
    if not isinstance(torch_info, dict) or not torch_info.get("cuda_available"):
        raise CampaignIntegrityError("PyTorch CUDA is not available in dl_final.")
    required_modules = (
        "jupyter",
        "nbconvert",
        "numpy",
        "pandas",
        "polars",
        "sklearn",
        "matplotlib",
        "seaborn",
        "catboost",
        "tabm",
        "rtdl_num_embeddings",
    )
    missing = [
        module
        for module in required_modules
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        raise CampaignIntegrityError(
            f"Missing required dl_final packages: {', '.join(missing)}"
        )
    disk = diagnostics.get("disk", {})
    free_bytes = int(disk.get("free_bytes", 0)) if isinstance(disk, dict) else 0
    if free_bytes < 25 * 1024**3:
        raise CampaignIntegrityError(
            f"Insufficient free disk space: {free_bytes / 1024**3:.1f} GiB; "
            "at least 25 GiB is required."
        )


def _campaign_states() -> list[Path]:
    root = WORKSPACE_ROOT / "output" / "canonical_campaigns"
    if not root.is_dir():
        return []
    return sorted(
        root.glob("canonical_*/campaign_state.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )


def _find_state(campaign_id: str | None) -> dict[str, object] | None:
    if campaign_id:
        path = (
            WORKSPACE_ROOT
            / "output"
            / "canonical_campaigns"
            / campaign_id
            / "campaign_state.json"
        )
        if not path.is_file():
            raise CampaignIntegrityError(f"Unknown campaign: {campaign_id}")
        return load_campaign_state(path)
    for path in _campaign_states():
        state = load_campaign_state(path)
        if state.get("status") != "COMPLETED":
            return state
    return None


def _input_hash(preflight: dict[str, object]) -> str:
    compact = [
        {
            "path": item["path"],
            "bytes": item["bytes"],
            "rows": item["rows"],
            "sha256": item["sha256"],
            "schema_sha256": item["schema_sha256"],
        }
        for item in preflight["files"]
    ]
    return _json_hash(compact)


def _expanded_environment(step_environment: dict[str, str]) -> dict[str, str]:
    values = os.environ.copy()
    values["PYTHONUNBUFFERED"] = "1"
    for key, raw_value in step_environment.items():
        value = str(raw_value)
        if key.endswith("_DATA_ROOT"):
            path = Path(value)
            if not path.is_absolute():
                value = str((WORKSPACE_ROOT / path).resolve())
        values[key] = value
    return values


def _scenario_progress(experiment_name: str) -> int:
    root = WORKSPACE_ROOT / "output" / "experiments" / experiment_name
    return sum(
        int((root / scenario / "reports").is_dir())
        for scenario in ("S1_Regional", "S2_Spatial", "S3_Temporal")
    )


def _stream_command(
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    log_path: Path,
    label: str,
    progress_callback=None,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line)
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()
    started = time.monotonic()
    last_heartbeat = started
    with log_path.open("a", encoding="utf-8") as log:
        while True:
            try:
                line = lines.get(timeout=1.0)
            except queue.Empty:
                line = ""
            if line is None:
                break
            if line:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            now = time.monotonic()
            if now - last_heartbeat >= 60:
                progress = (
                    f" | {progress_callback()}" if progress_callback is not None else ""
                )
                message = (
                    f"{label} alive | elapsed={(now - started) / 3600:.2f} h"
                    f"{progress}\n"
                )
                print(message, end="", flush=True)
                log.write(message)
                log.flush()
                last_heartbeat = now
    return process.wait()


def _selected_steps(start_at: str | None, stop_after: str | None):
    keys = [step.key for step in CANONICAL_STEPS]
    start = keys.index(start_at) if start_at else 0
    stop = keys.index(stop_after) + 1 if stop_after else len(keys)
    if start >= stop:
        raise CampaignIntegrityError("--start-at must precede --stop-after")
    return CANONICAL_STEPS[start:stop]


def _print_plan() -> None:
    print("Canonical clean-taxonomy campaign")
    print("Input: data/02_processed_v3_clean_taxonomy")
    print("Archive: output/experiments -> output/archive/pre_<campaign>/experiments")
    for index, step in enumerate(CANONICAL_STEPS, start=1):
        deps = f" | depends on {','.join(step.dependencies)}" if step.dependencies else ""
        print(
            f"[{index:02d}/{len(CANONICAL_STEPS):02d}] {step.key}: "
            f"{step.notebook} -> {step.experiment_name}{deps}"
        )
    print("E15 is intentionally excluded; E16 supersedes it.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the canonical clean-taxonomy experimental campaign."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--new-campaign", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--start-at", choices=[step.key for step in CANONICAL_STEPS])
    parser.add_argument("--stop-after", choices=[step.key for step in CANONICAL_STEPS])
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    _print_plan()
    if args.dry_run:
        return 0

    missing_notebooks = [
        step.notebook
        for step in CANONICAL_STEPS
        if not (WORKSPACE_ROOT / step.notebook).is_file()
    ]
    if missing_notebooks:
        raise CampaignIntegrityError(
            f"Missing campaign notebooks: {missing_notebooks}"
        )

    print("\nPRE-FLIGHT | validating nine immutable inputs...")
    preflight = preflight_dataset(WORKSPACE_ROOT, EXPECTED_CLASS_IDS)
    current_input_hash = _input_hash(preflight)
    config = campaign_configuration()
    current_config_hash = _json_hash(config)
    if args.preflight_only:
        print(
            f"PRE-FLIGHT OK | files={len(preflight['files'])} | "
            f"classes={preflight['class_ids']} | input={current_input_hash[:12]}"
        )
        return 0
    diagnostics = environment_diagnostics()
    validate_runtime_environment(diagnostics)

    if args.new_campaign and args.resume:
        raise CampaignIntegrityError("--new-campaign and --resume are mutually exclusive")
    state = None if args.new_campaign else _find_state(args.resume)
    if state is None:
        if _campaign_states() and not args.new_campaign:
            raise CampaignIntegrityError(
                "All previous campaigns are complete. Use --new-campaign to "
                "explicitly archive the current outputs and start another run."
            )
        campaign_id = datetime.now().strftime("canonical_%Y%m%d_%H%M%S")
        state = create_campaign_state(
            WORKSPACE_ROOT, campaign_id, [step.key for step in CANONICAL_STEPS]
        )
        state["configuration_sha256"] = current_config_hash
        state["input_sha256"] = current_input_hash
        save_campaign_state(state)
        campaign_root = Path(str(state["_state_path"])).parent
        atomic_write_json(campaign_root / "campaign_configuration.json", config)
        atomic_write_json(campaign_root / "input_manifest.json", preflight)
        atomic_write_json(campaign_root / "environment_manifest.json", diagnostics)
        archive_experiment_tree(WORKSPACE_ROOT, state)
    else:
        if state.get("configuration_sha256") != current_config_hash:
            campaign_root = Path(str(state["_state_path"])).parent
            saved_configuration_path = (
                campaign_root / "campaign_configuration.json"
            )
            if not saved_configuration_path.is_file():
                raise CampaignIntegrityError(
                    "Campaign configuration changed and its saved manifest is missing."
                )
            with saved_configuration_path.open("r", encoding="utf-8") as handle:
                saved_configuration = json.load(handle)
            _accept_orchestrator_hotfix(
                state,
                campaign_root,
                saved_configuration,
                config,
                current_config_hash,
            )
        if state.get("input_sha256") != current_input_hash:
            raise CampaignIntegrityError(
                "Canonical input files changed since the interrupted run."
            )
        recover_interrupted_steps(
            WORKSPACE_ROOT,
            state,
            {step.key: step.experiment_name for step in CANONICAL_STEPS},
        )

    selected = _selected_steps(args.start_at, args.stop_after)
    if args.start_at:
        previous = CANONICAL_STEPS[: CANONICAL_STEPS.index(selected[0])]
        incomplete = [
            step.key
            for step in previous
            if state["steps"][step.key]["status"] != "COMPLETED"
        ]
        if incomplete:
            raise CampaignIntegrityError(
                f"Cannot start at {args.start_at}; prior steps incomplete: {incomplete}"
            )

    campaign_root = Path(str(state["_state_path"])).parent
    notebooks_root = WORKSPACE_ROOT / "notebooks"
    for overall_index, step in enumerate(CANONICAL_STEPS, start=1):
        if step not in selected:
            continue
        step_state = state["steps"][step.key]
        if step_state["status"] == "COMPLETED":
            print(f"[{overall_index:02d}/15 {step.key}] already validated; skipping.")
            continue
        missing_dependencies = [
            dependency
            for dependency in step.dependencies
            if state["steps"][dependency]["status"] != "COMPLETED"
        ]
        if missing_dependencies:
            raise CampaignIntegrityError(
                f"{step.key} dependencies are incomplete: {missing_dependencies}"
            )

        label = f"[{overall_index:02d}/15 {step.key}]"
        print("\n" + "=" * 90)
        print(f"{label} START | {step.description}")
        print(f"{label} output={step.experiment_name}")
        transition_step(state, step.key, "RUNNING", message="Notebook execution started.")
        command = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            Path(step.notebook).name,
            "--output",
            step.executed_notebook,
            "--ExecutePreprocessor.timeout=-1",
        ]
        return_code = _stream_command(
            command,
            cwd=notebooks_root,
            environment=_expanded_environment(dict(step.environment)),
            log_path=campaign_root / "logs" / f"{step.key}.log",
            label=(
                label
            ),
            progress_callback=lambda experiment=step.experiment_name: (
                f"scenario outputs={_scenario_progress(experiment)}/3"
            ),
        )
        step_state["return_code"] = return_code
        step_state["log_path"] = str(
            (campaign_root / "logs" / f"{step.key}.log").relative_to(WORKSPACE_ROOT)
        )
        save_campaign_state(state)
        if return_code != 0:
            transition_step(
                state,
                step.key,
                "FAILED",
                message=f"nbconvert returned {return_code}",
            )
            raise CampaignIntegrityError(
                f"{step.key} failed with return code {return_code}. "
                "Run the same command to quarantine the partial output and resume."
            )
        executed = notebooks_root / step.executed_notebook
        if not executed.is_file() or executed.stat().st_size == 0:
            transition_step(
                state, step.key, "FAILED", message="Executed notebook was not written."
            )
            raise CampaignIntegrityError(f"Missing executed notebook: {executed}")

        transition_step(state, step.key, "VALIDATING")
        validation = validate_step_artifacts(WORKSPACE_ROOT, step)
        validation["prediction_pruning"] = prune_noncanonical_predictions(
            WORKSPACE_ROOT, step
        )
        transition_step(
            state,
            step.key,
            "COMPLETED",
            message="Notebook and artifact validation completed.",
            validation=validation,
        )
        print(
            f"{label} COMPLETE | artifacts={validation['files_checked']} | "
            f"CSV rows checked={validation['csv_rows_checked']:,}"
        )

    remaining = [
        key
        for key, value in state["steps"].items()
        if value["status"] != "COMPLETED"
    ]
    consolidate_campaign(WORKSPACE_ROOT, str(state["campaign_id"]))
    if remaining:
        state["status"] = "PARTIAL"
        state["message"] = f"Stopped with pending steps: {remaining}"
    else:
        state["status"] = "COMPLETED"
        state["completed_at"] = datetime.now().astimezone().isoformat()
        state["message"] = "All 15 canonical stages completed and validated."
    save_campaign_state(state)
    print("\n" + "=" * 90)
    print(
        f"CAMPAIGN {state['status']} | id={state['campaign_id']} | "
        f"consolidated={campaign_root / 'consolidated'}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CampaignIntegrityError as exc:
        print(f"\nCAMPAIGN ABORTED SAFELY: {exc}", file=sys.stderr)
        raise SystemExit(2)
