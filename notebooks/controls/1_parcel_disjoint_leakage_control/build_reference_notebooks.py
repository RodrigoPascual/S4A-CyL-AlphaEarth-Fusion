"""Generate narrow, auditable clones of the authoritative E05/E07 notebooks."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from parcel_disjoint_protocol import PROTOCOL_VERSION


E05_SOURCE = "notebooks/03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb"
E07_SOURCE = "notebooks/04_E07_regularized_dynamic_ensembler_clean_taxonomy.ipynb"
E07_SCRIPT_SOURCE = "scripts/run_e07_experiment.py"


def _source(cell: dict[str, Any]) -> str:
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else str(value)


def _set_source(cell: dict[str, Any], source: str) -> None:
    cell["source"] = source.splitlines(keepends=True)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _read_notebook(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("nbformat") != 4 or not isinstance(payload.get("cells"), list):
        raise ValueError(f"Invalid notebook (nbformat 4 expected): {path}")
    return payload


def _write_notebook(payload: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # write_bytes, not write_text: on Windows the latter turns every newline
    # into CRLF, which silently converts whatever this generator emits.
    path.write_bytes(json.dumps(payload, ensure_ascii=False, indent=1).encode("utf-8"))
    return path


def _new_cell(cell_type: str, source: str) -> dict[str, Any]:
    cell: dict[str, Any] = {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if cell_type == "code":
        cell.update({"execution_count": None, "outputs": []})
    return cell


def _clean_execution(payload: dict[str, Any]) -> None:
    for cell in payload["cells"]:
        if cell.get("cell_type") == "code":
            cell["execution_count"] = None
            cell["outputs"] = []


def _replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {label} replacement, found {count}")
    return source.replace(old, new)


def _receipt(
    source_path: Path,
    generated_path: Path,
    source_notebook: dict[str, Any],
    generated_notebook: dict[str, Any],
    changed_indices: list[int],
) -> dict[str, Any]:
    rows = []
    for index, source_cell in enumerate(source_notebook["cells"]):
        generated_cell = generated_notebook["cells"][index + 1]
        rows.append(
            {
                "source_cell": index,
                "generated_cell": index + 1,
                "cell_type": source_cell["cell_type"],
                "changed": index in changed_indices,
                "source_sha256": _sha256_text(_source(source_cell)),
                "generated_sha256": _sha256_text(_source(generated_cell)),
            }
        )
    unexplained = [
        row["source_cell"]
        for row in rows
        if row["source_sha256"] != row["generated_sha256"]
        and row["source_cell"] not in changed_indices
    ]
    if unexplained:
        raise RuntimeError(f"Unexplained notebook source changes: {unexplained}")
    return {
        "protocol_version": PROTOCOL_VERSION,
        "source_notebook": str(source_path),
        "generated_notebook": str(generated_path),
        "changed_source_cells": changed_indices,
        "unexplained_source_changes": unexplained,
        "cells": rows,
    }


def build_e05_clone(project_root: Path, destination: Path) -> tuple[Path, Path]:
    source_path = project_root / E05_SOURCE
    source_notebook = _read_notebook(source_path)
    notebook = copy.deepcopy(source_notebook)
    _clean_execution(notebook)
    changed: list[int] = []

    provenance = _new_cell(
        "markdown",
        """# REFERENCE CLONE — parcel-disjoint control

This notebook is a narrow clone of the authoritative E05 clean-taxonomy source.
The expert architectures, feature preprocessing, losses, optimizers, schedules,
candidate families, and metrics remain unchanged. Approved differences are:
prepared parcel-disjoint inputs, locked original class order, grouped
`meta_fit/meta_select`, strict fixed-test identity checks, and a new output root.
See `artifacts/source_equivalence/e05_clone_diff.json` before execution.
""",
    )

    # Control panel: robust root, isolated inputs/outputs, explicit class order.
    index = 2
    control = _source(notebook["cells"][index])
    control = _replace_once(
        control,
        'EXPERIMENT_NAME = "E05_contextual_meta_learner_benchmark_clean_taxonomy"',
        # The arm is chosen by the launcher, never by editing this notebook: both
        # arms must run byte-identical model code for the comparison to mean
        # anything, so the only thing that varies is where inputs and outputs live.
        'P1_ARM = os.environ.get("P1_ARM", "parcel_disjoint")\n'
        'if P1_ARM not in {"parcel_disjoint", "size_matched_leaky"}:\n'
        '    raise ValueError(f"Unknown P1_ARM: {P1_ARM}")\n'
        'EXPERIMENT_NAME = {\n'
        '    "parcel_disjoint": "P1_E05_parcel_disjoint_control",\n'
        '    "size_matched_leaky": "P1_E05_size_matched_leaky_control",\n'
        '}[P1_ARM]\n'
        # Replicates rerun the same arm into their own output root. The experts
        # are not seeded, so a rerun is an independent draw of their training;
        # the meta-learner seed is moved separately through E05_META_RANDOM_STATE.
        'P1_REPLICATE = os.environ.get("P1_REPLICATE", "").strip()\n'
        'if P1_REPLICATE:\n'
        '    EXPERIMENT_NAME = f"{EXPERIMENT_NAME}_{P1_REPLICATE}"',
        "E05 experiment name",
    )
    control = _replace_once(
        control,
        'DATA_ROOT = Path("../data/02_processed_v3_clean_taxonomy")\nSCENARIO_DATA_PATH = DATA_ROOT / SCENARIO_NAME if RUN_SINGLE_SCENARIO else None',
        '''EXPERIMENT_DIR = Path(os.environ.get(
    "P1_EXPERIMENT_DIR",
    Path.cwd() / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control",
)).resolve()
if not (EXPERIMENT_DIR / "parcel_disjoint_protocol.py").exists():
    for candidate in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        possible = candidate / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control"
        if (possible / "parcel_disjoint_protocol.py").exists():
            EXPERIMENT_DIR = possible
            break
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))
from parcel_disjoint_protocol import (
    CLASS_ORDER as P1_CLASS_ORDERS,
    PROTOCOL_VERSION as P1_PROTOCOL_VERSION,
    ordered_key_hash,
    ordered_label_hash,
)
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
# The source notebook lives in `notebooks/` and imports its neighbours there
# (e05_e06_visual_refresh) with nothing but the working directory to find them.
# This clone runs from the experiment directory, so that import would fail --
# and it sits at the end of the interpretability cell, i.e. three hours into a
# scenario, after the training and every result has already been written.
P1_SOURCE_NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"
if str(P1_SOURCE_NOTEBOOK_DIR) not in sys.path:
    sys.path.insert(0, str(P1_SOURCE_NOTEBOOK_DIR))
P1_PREPARED_DATA_ROOT = Path(os.environ.get(
    "P1_PREPARED_DATA_ROOT",
    PROJECT_ROOT / "output" / "experiments" / "P1_parcel_disjoint_leakage_control" / "_prepared_data" / ("paired_fixed_test" if P1_ARM == "parcel_disjoint" else P1_ARM),
)).resolve()
DATA_ROOT = P1_PREPARED_DATA_ROOT
SCENARIO_DATA_PATH = DATA_ROOT / SCENARIO_NAME if RUN_SINGLE_SCENARIO else None
P1_CLASS_ORDER = P1_CLASS_ORDERS.get(SCENARIO_KEY) if RUN_SINGLE_SCENARIO else None
P1_REFERENCE_E05_ROOT = PROJECT_ROOT / "output" / "experiments" / "E05_contextual_meta_learner_benchmark_clean_taxonomy"''',
        "E05 data root",
    )
    control = _replace_once(
        control,
        'OUTPUT_ROOT = Path("../output/experiments") / EXPERIMENT_NAME',
        'OUTPUT_ROOT = PROJECT_ROOT / "output" / "experiments" / EXPERIMENT_NAME',
        "E05 output root",
    )
    control = control.replace(
        "03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb --output 03_E05_clean_taxonomy_ALL_executed.ipynb",
        "01_P1_E05_parcel_disjoint_control.ipynb --output 01_P1_E05_parcel_disjoint_ALL_executed.ipynb",
    )
    control = _replace_once(control, "import os\nfrom pathlib", "import os\nimport sys\nfrom pathlib", "sys import")
    _set_source(notebook["cells"][index], control)
    changed.append(index)

    # Launcher must call this nested clone, never the original source.
    index = 4
    launcher = _source(notebook["cells"][index])
    launcher = _replace_once(
        launcher,
        'notebook_name = Path("03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb")',
        'notebook_name = EXPERIMENT_DIR / "01_P1_E05_parcel_disjoint_control.ipynb"',
        "E05 launcher notebook",
    )
    launcher = _replace_once(
        launcher,
        'out_name = f"03_E05_clean_taxonomy_{sk}_executed.ipynb"',
        'out_name = f"01_P1_E05_parcel_disjoint_{sk}_executed.ipynb"',
        "E05 launcher output",
    )
    launcher = _replace_once(
        launcher,
        "subprocess.run(cmd, check=True, env=env)",
        '''receipt = OUTPUT_ROOT / sk / "SCENARIO_COMPLETE.json"
        if receipt.exists():
            try:
                done = json.loads(receipt.read_text(encoding="utf-8"))
            except Exception:
                done = {}
            if (done.get("protocol_version") == P1_PROTOCOL_VERSION
                    and done.get("arm") == P1_ARM):
                print(f"{sk}: ya completado en una ejecucion anterior, se omite.")
                continue
        subprocess.run(cmd, check=True, env=env, cwd=str(EXPERIMENT_DIR))
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps({
            "protocol_version": P1_PROTOCOL_VERSION,
            "arm": P1_ARM,
            "scenario": sk,
        }, indent=2), encoding="utf-8")''',
        "E05 launcher cwd",
    )
    launcher = _replace_once(
        launcher,
        "    import subprocess\n    import sys\n    import os\n",
        "    import json\n    import subprocess\n    import sys\n    import os\n",
        "E05 launcher json import",
    )
    _set_source(notebook["cells"][index], launcher)
    changed.append(index)

    # Existing split audit becomes strict and verifies fixed-test identity.
    index = 7
    audit = _source(notebook["cells"][index])
    audit += '''

    # P1 strict physical-parcel and fixed-test identity contracts.
    # The expected overlap pattern depends on the arm.  Arm C must be fully
    # disjoint.  Arm B must keep the development/test channel open -- that is the
    # whole point of it -- but must still keep train and val apart, so that the
    # only difference between the two arms is test leakage.
    train_val_leaks = [
        row for row in overlap_report
        if row["parcel_id_overlap"] > 0 and row["pair"] == "train_vs_val"
    ]
    test_leaks = [
        row for row in overlap_report
        if row["parcel_id_overlap"] > 0 and row["pair"] in ("train_vs_test", "val_vs_test")
    ]
    if train_val_leaks:
        raise AssertionError(f"P1 requires disjoint train/val parcel_id in every arm: {train_val_leaks}")
    if P1_ARM == "parcel_disjoint":
        if test_leaks:
            raise AssertionError(f"P1 parcel_disjoint arm requires no test parcel reuse: {test_leaks}")
        physical_leaks = []
    else:
        # The preflight already decided whether this protocol has a leakage
        # channel at all; re-deriving it here from the prepared split alone
        # would abort on a protocol that is simply parcel-disjoint at source.
        import pandas as _pd
        _manifest_path = (
            PROJECT_ROOT / "output" / "experiments"
            / "P1_parcel_disjoint_leakage_control" / "manifests"
            / "size_matched_leaky" / f"{SCENARIO_KEY}_manifest.csv.gz"
        )
        _channel = "open"
        if _manifest_path.exists():
            _cols = _pd.read_csv(_manifest_path, nrows=0).columns
            if "leakage_channel" in _cols:
                _channel = _pd.read_csv(
                    _manifest_path, usecols=["leakage_channel"], nrows=1
                )["leakage_channel"].iloc[0]
        if not test_leaks and _channel == "open":
            raise AssertionError(
                "P1 size_matched_leaky arm shares no parcel with test although the "
                "source pool has recurrent parcels; the comparator is invalid"
            )
        if not test_leaks:
            print(f"P1 NOTE: {SCENARIO_KEY} has no leakage channel at source; "
                  "arm B coincides with arm C here.")
        physical_leaks = test_leaks
    import pandas as pd
    current_test = (
        pl.scan_csv(required_files["test"])
        .select(["parcel_id", "year", TARGET_COL])
        .filter(pl.col(TARGET_COL).is_in(list(P1_CLASS_ORDER)))
        .collect(engine="streaming")
        .to_pandas()
    )
    reference_context_path = P1_REFERENCE_E05_ROOT / SCENARIO_KEY / "diagnostics" / "e05_test_meta_context.csv.gz"
    if not reference_context_path.exists():
        raise FileNotFoundError(f"Missing authoritative E05 test context: {reference_context_path}")
    reference_test = pd.read_csv(reference_context_path, usecols=["parcel_id", "year", TARGET_COL])
    current_key_hash = ordered_key_hash(current_test)
    reference_key_hash = ordered_key_hash(reference_test)
    current_label_hash = ordered_label_hash(current_test)
    reference_label_hash = ordered_label_hash(reference_test)
    if current_key_hash != reference_key_hash or current_label_hash != reference_label_hash:
        raise AssertionError(
            "Prepared fixed test differs from authoritative E05 context: "
            f"key={current_key_hash}/{reference_key_hash}, label={current_label_hash}/{reference_label_hash}"
        )
    p1_identity = {
        "protocol_version": P1_PROTOCOL_VERSION,
        "arm": P1_ARM,
        "scenario": SCENARIO_KEY,
        "n_test_rows": len(current_test),
        "ordered_test_key_sha256": current_key_hash,
        "ordered_test_label_sha256": current_label_hash,
        "parcel_overlap_rows": physical_leaks,
    }
    (REPORT_DIR / "p1_fixed_test_identity.json").write_text(json.dumps(p1_identity, indent=2), encoding="utf-8")
    print("P1 PASS: physical parcels are disjoint and fixed-test identity matches E05.")
'''
    _set_source(notebook["cells"][index], audit)
    changed.append(index)

    # Lock class-code -> model-index mapping to the executed E05 mapping.
    mapping_old_sentinel = '''            if is_train:
                top_classes = df.select(pl.col(target_col)).group_by(target_col).len().sort("len", descending=True).head(CONFIG["top_k"])[target_col].to_list()
                self.class_mapping = {label: idx for idx, label in enumerate(top_classes)}'''
    mapping_old_alpha = '''            if is_train:
                # 🚀 OPTIMIZACIÓN: Sintaxis moderna de Polars para evitar DeprecationWarnings
                top_classes = df.select(pl.col(target_col)).group_by(target_col).len().sort("len", descending=True).head(CONFIG["top_k"])[target_col].to_list()
                self.class_mapping = {label: idx for idx, label in enumerate(top_classes)}'''
    mapping_new = '''            if is_train:
                top_classes = list(P1_CLASS_ORDER)
                missing_classes = sorted(set(top_classes) - set(df[target_col].unique().to_list()))
                if missing_classes:
                    raise ValueError(f"P1 prepared train is missing locked E05 classes: {missing_classes}")
                self.class_mapping = {label: idx for idx, label in enumerate(top_classes)}'''
    for index, old_mapping in ((15, mapping_old_sentinel), (20, mapping_old_alpha)):
        source = _replace_once(_source(notebook["cells"][index]), old_mapping, mapping_new, f"class mapping cell {index}")
        _set_source(notebook["cells"][index], source)
        changed.append(index)

    # Validation subdivision must also be group-disjoint.
    index = 24
    meta = _source(notebook["cells"][index])
    meta = _replace_once(
        meta,
        "    from sklearn.model_selection import train_test_split\n",
        "    from parcel_disjoint_protocol import grouped_meta_split_indices\n",
        "E05 meta import",
    )
    meta = _replace_once(
        meta,
        "    idx_fit, idx_select = train_test_split(idx_all, test_size=E05_META_SELECT_SIZE, random_state=E05_META_RANDOM_STATE, stratify=y_val)",
        '''    idx_fit, idx_select = grouped_meta_split_indices(
        ctx_val,
        y_val,
        select_size=E05_META_SELECT_SIZE,
        seed=E05_META_RANDOM_STATE,
    )
    meta_fit_parcels = set(ctx_val.iloc[idx_fit]["parcel_id"].astype(str))
    meta_select_parcels = set(ctx_val.iloc[idx_select]["parcel_id"].astype(str))
    if meta_fit_parcels & meta_select_parcels:
        raise AssertionError("P1 meta_fit/meta_select parcel overlap")
    pd.DataFrame([
        {"split": "meta_fit", "rows": len(idx_fit), "parcels": len(meta_fit_parcels)},
        {"split": "meta_select", "rows": len(idx_select), "parcels": len(meta_select_parcels)},
    ]).to_csv(REPORT_DIR / "p1_grouped_meta_split.csv", index=False)''',
        "E05 grouped meta split",
    )
    _set_source(notebook["cells"][index], meta)
    changed.append(index)

    notebook["cells"].insert(0, provenance)
    notebook.setdefault("metadata", {})["p1_protocol_version"] = PROTOCOL_VERSION
    notebook["metadata"]["source_notebook"] = E05_SOURCE
    notebook["metadata"]["approved_changed_source_cells"] = changed

    output_path = destination / "01_P1_E05_parcel_disjoint_control.ipynb"
    _write_notebook(notebook, output_path)
    receipt_path = destination / "artifacts/source_equivalence/e05_clone_diff.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_bytes(
        json.dumps(
            _receipt(source_path, output_path, source_notebook, notebook, changed), indent=2
        ).encode("utf-8")
    )
    return output_path, receipt_path


def build_e07_clone(project_root: Path, destination: Path) -> tuple[Path, Path, Path]:
    source_path = project_root / E07_SOURCE
    source_notebook = _read_notebook(source_path)
    notebook = copy.deepcopy(source_notebook)
    _clean_execution(notebook)

    provenance = _new_cell(
        "markdown",
        """# REFERENCE CLONE — parcel-disjoint E07

This clone consumes only `P1_E05_parcel_disjoint_control` outputs. The router
implementation is copied from the authoritative E07 script with one scientific
change: `meta_fit/meta_select` is grouped by physical `parcel_id`.
""",
    )
    index = 1
    control = _source(notebook["cells"][index])
    old_root = '''NOTEBOOK_DIR = Path.cwd().resolve()
if NOTEBOOK_DIR.name == "notebooks":
    WORKSPACE_ROOT = NOTEBOOK_DIR.parent
else:
    WORKSPACE_ROOT = NOTEBOOK_DIR
    NOTEBOOK_DIR = WORKSPACE_ROOT / "notebooks"

SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))'''
    new_root = '''EXPERIMENT_DIR = Path(os.environ.get(
    "P1_EXPERIMENT_DIR",
    Path.cwd() / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control",
)).resolve()
if not (EXPERIMENT_DIR / "run_e07_parcel_disjoint.py").exists():
    for candidate in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        possible = candidate / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control"
        if (possible / "run_e07_parcel_disjoint.py").exists():
            EXPERIMENT_DIR = possible
            break
WORKSPACE_ROOT = EXPERIMENT_DIR.parents[2]
NOTEBOOK_DIR = EXPERIMENT_DIR
# SCRIPTS_DIR stays on the path exactly as in the authoritative notebook: the
# router implementation imports e07_dynamic_ensembler from there, and this clone
# no longer sits beside it.
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
for _path in (EXPERIMENT_DIR, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))'''
    control = _replace_once(control, old_root, new_root, "E07 root discovery")
    control = _replace_once(
        control,
        'os.environ.setdefault("E07_EXPERIMENT_NAME", "E07_regularized_dynamic_ensembler_clean_taxonomy")',
        # Same arm switch as E05: the router code is identical across arms and
        # only its input and output roots move.
        'P1_ARM = os.environ.get("P1_ARM", "parcel_disjoint")\n'
        'if P1_ARM not in {"parcel_disjoint", "size_matched_leaky"}:\n'
        '    raise ValueError(f"Unknown P1_ARM: {P1_ARM}")\n'
        'os.environ.setdefault("E07_EXPERIMENT_NAME", {\n'
        '    "parcel_disjoint": "P1_E07_router_parcel_disjoint",\n'
        '    "size_matched_leaky": "P1_E07_router_size_matched_leaky",\n'
        '}[P1_ARM])',
        "E07 experiment name",
    )
    control = _replace_once(
        control,
        'os.environ.setdefault("E07_E05_EXPERIMENT_NAME", "E05_contextual_meta_learner_benchmark_clean_taxonomy")',
        'os.environ.setdefault("E07_E05_EXPERIMENT_NAME", {\n'
        '    "parcel_disjoint": "P1_E05_parcel_disjoint_control",\n'
        '    "size_matched_leaky": "P1_E05_size_matched_leaky_control",\n'
        '}[P1_ARM])',
        "E07 E05 dependency",
    )
    control = _replace_once(
        control,
        "from run_e07_experiment import (",
        "from run_e07_parcel_disjoint import (",
        "E07 local import",
    )
    _set_source(notebook["cells"][index], control)

    index = 3
    launcher = _source(notebook["cells"][index])
    launcher = _replace_once(
        launcher,
        'notebook_name = "04_E07_regularized_dynamic_ensembler_clean_taxonomy.ipynb"',
        'notebook_name = "02_P1_E07_router_parcel_disjoint.ipynb"',
        "E07 launcher notebook",
    )
    launcher = _replace_once(
        launcher,
        'output_name = f"04_E07_clean_taxonomy_{scenario_key}_executed.ipynb"',
        'output_name = f"02_P1_E07_parcel_disjoint_{scenario_key}_executed.ipynb"',
        "E07 launcher output",
    )
    # Same restart tolerance as E05: this machine reboots often enough that an
    # all-or-nothing run of several hours is not a safe assumption.
    launcher = _replace_once(
        launcher,
        """        subprocess.run(
            command,
            cwd=NOTEBOOK_DIR,
            env=child_environment,
            check=True,
        )""",
        """        e07_receipt = (
            Path(os.environ["S4A_FUSION_ROOT"]) / "output" / "experiments"
            / os.environ["E07_EXPERIMENT_NAME"] / scenario_key
            / "SCENARIO_COMPLETE.json"
        )
        if e07_receipt.exists():
            try:
                done = json.loads(e07_receipt.read_text(encoding="utf-8"))
            except Exception:
                done = {}
            if done.get("arm") == P1_ARM:
                print(f"{scenario_key}: ya completado, se omite.")
                continue
        subprocess.run(
            command,
            cwd=NOTEBOOK_DIR,
            env=child_environment,
            check=True,
        )
        e07_receipt.parent.mkdir(parents=True, exist_ok=True)
        e07_receipt.write_text(
            json.dumps({"arm": P1_ARM, "scenario": scenario_key}, indent=2),
            encoding="utf-8",
        )""",
        "E07 launcher resume",
    )
    launcher = "import json\n" + launcher
    _set_source(notebook["cells"][index], launcher)

    notebook["cells"].insert(0, provenance)
    notebook.setdefault("metadata", {})["p1_protocol_version"] = PROTOCOL_VERSION
    notebook["metadata"]["source_notebook"] = E07_SOURCE
    notebook["metadata"]["approved_changed_source_cells"] = [1, 3]
    notebook_path = destination / "02_P1_E07_router_parcel_disjoint.ipynb"
    _write_notebook(notebook, notebook_path)

    source_script_path = project_root / E07_SCRIPT_SOURCE
    script = source_script_path.read_text(encoding="utf-8")
    # The authoritative script lives in `scripts/` and imports its neighbour
    # `e07_dynamic_ensembler` from there. This clone lives in the experiment
    # directory, so that neighbour is no longer beside it and the import fails
    # seven seconds into the gate, after E05 has already spent twelve hours.
    # Resolve both directories here rather than relying on the caller's path.
    script = _replace_once(
        script,
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.model_selection import train_test_split\n"
        "\n"
        "_CLONE_DIR = Path(__file__).resolve().parent\n"
        "for _extra in (_CLONE_DIR, _CLONE_DIR.parents[2] / \"scripts\"):\n"
        "    if str(_extra) not in sys.path:\n"
        "        sys.path.insert(0, str(_extra))\n"
        "\n"
        "from parcel_disjoint_protocol import grouped_meta_split_indices\n",
        "E07 protocol import",
    )
    script = _replace_once(
        script, "import runpy\n", "import runpy\nimport sys\n", "E07 sys import"
    )
    old_split = '''    all_indices = np.arange(len(y_val))
    meta_fit, meta_select = train_test_split(
        all_indices,
        test_size=config.meta_select_size,
        random_state=config.seed,
        stratify=y_val,
    )'''
    new_split = '''    meta_fit, meta_select = grouped_meta_split_indices(
        context_val,
        y_val,
        select_size=config.meta_select_size,
        seed=config.seed,
    )
    fit_parcels = set(context_val.iloc[meta_fit]["parcel_id"].astype(str))
    select_parcels = set(context_val.iloc[meta_select]["parcel_id"].astype(str))
    if fit_parcels & select_parcels:
        raise AssertionError("P1 E07 meta_fit/meta_select parcel overlap")'''
    script = _replace_once(script, old_split, new_split, "E07 grouped meta split")
    script_path = destination / "run_e07_parcel_disjoint.py"
    script_path.write_bytes(script.encode("utf-8"))

    receipt_path = destination / "artifacts/source_equivalence/e07_clone_diff.json"
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(
            {
                "protocol_version": PROTOCOL_VERSION,
                "source_notebook": E07_SOURCE,
                "generated_notebook": str(notebook_path),
                "changed_source_cells": [1, 3],
                "source_script": E07_SCRIPT_SOURCE,
                "source_script_sha256": hashlib.sha256(source_script_path.read_bytes()).hexdigest(),
                "generated_script_sha256": hashlib.sha256(script_path.read_bytes()).hexdigest(),
                "approved_script_changes": ["protocol import", "grouped meta_fit/meta_select"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return notebook_path, script_path, receipt_path


def build_audit_notebook(destination: Path) -> Path:
    cells = [
        _new_cell("markdown", """# P1 — Parcel-disjoint leakage control preflight

## Scientific objective

Test the parcel-leakage concern while preserving the authoritative E05 test
population and every modelling choice. This notebook performs data lineage,
split construction, and fail-fast checks only. It does not train a model.
"""),
        _new_cell("markdown", """## Authoritative lineage

Raw fused fragments → `02_Data_Curation_Reconstruction_clean_taxonomy_executed`
→ one row per `parcel_id + year` → E05. The current control changes the identity
constraint from parcel-year to physical `parcel_id` and keeps the E05 fixed test.
"""),
        _new_cell("markdown", "## Configuration\n\nAll paths are relative to the discovered project root or explicit environment variables."),
        _new_cell("code", '''import os, sys, json, hashlib
from pathlib import Path
import pandas as pd
import polars as pl

EXPERIMENT_DIR = Path.cwd().resolve()
if not (EXPERIMENT_DIR / "parcel_disjoint_protocol.py").exists():
    for candidate in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        possible = candidate / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control"
        if (possible / "parcel_disjoint_protocol.py").exists():
            EXPERIMENT_DIR = possible
            break
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))
from parcel_disjoint_protocol import *

PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
DATA_ROOT = Path(os.environ.get("P1_SOURCE_DATA_ROOT", PROJECT_ROOT / "data/02_processed_v3_clean_taxonomy"))
P1_ROOT = PROJECT_ROOT / "output/experiments/P1_parcel_disjoint_leakage_control"
REFERENCE_E05_ROOT = PROJECT_ROOT / "output/experiments/E05_contextual_meta_learner_benchmark_clean_taxonomy"
MANIFEST_ROOT = P1_ROOT / "manifests/paired_fixed_test"
PREPARED_ROOT = P1_ROOT / "_prepared_data/paired_fixed_test"
# Arm B lives beside arm C and is built from it, so the two can never drift.
LEAKY_MANIFEST_ROOT = P1_ROOT / "manifests/size_matched_leaky"
LEAKY_PREPARED_ROOT = P1_ROOT / "_prepared_data/size_matched_leaky"
REPORT_ROOT = P1_ROOT / "preflight"
# Decompressing 53 GB to read a handful of identifier columns is the whole cost
# of a restart, and this machine restarts often. The cache keys on file size and
# mtime, so a regenerated source invalidates its own entry.
METADATA_CACHE = P1_ROOT / "_metadata_cache"
for path in (MANIFEST_ROOT, PREPARED_ROOT, LEAKY_MANIFEST_ROOT, LEAKY_PREPARED_ROOT, REPORT_ROOT, METADATA_CACHE):
    path.mkdir(parents=True, exist_ok=True)
SCENARIOS = {"S1_Regional": "Escenario_1_Regional", "S2_Spatial": "Escenario_2_Spatial", "S3_Temporal": "Escenario_3_Temporal"}
P1_MATERIALIZE = int(os.environ.get("P1_MATERIALIZE", "0"))
# Manifests are always built for both arms -- they are small and arm B is derived
# from arm C, so they must be built together.  Materializing the feature tables
# is what costs disk, so that step can be done one arm at a time.
P1_ARMS = tuple(a.strip() for a in os.environ.get("P1_ARMS", "parcel_disjoint,size_matched_leaky").split(",") if a.strip())
unknown_arms = [a for a in P1_ARMS if a not in ("parcel_disjoint", "size_matched_leaky")]
if unknown_arms:
    raise ProtocolError(f"Unknown P1_ARMS entries: {unknown_arms}")
print({"protocol": PROTOCOL_VERSION, "project_root": str(PROJECT_ROOT), "data_root": str(DATA_ROOT), "materialize": P1_MATERIALIZE, "arms": P1_ARMS})'''),
        _new_cell("markdown", "## Input schema\n\nRead metadata only; verify required columns and record feature counts without loading feature matrices."),
        _new_cell("code", '''scenario_paths = {}
schema_rows = []
inventory_rows = []
for scenario_key, scenario_name in SCENARIOS.items():
    paths = {split: DATA_ROOT / scenario_name / f"{split}_fused_clean.csv.gz" for split in ("train", "val", "test")}
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing v3 inputs:\\n" + "\\n".join(missing))
    header = pl.scan_csv(paths["train"]).collect_schema().names()
    sentinel = [c for c in header if "_vec_sent" in c]
    alpha = [c for c in header if "_vec_alph" in c]
    if len(sentinel) != SENTINEL_FEATURE_COUNT or len(alpha) != ALPHA_FEATURE_COUNT:
        raise ProtocolError(f"{scenario_key}: feature counts are Sentinel={len(sentinel)}, Alpha={len(alpha)}")
    row_counts = {split: pl.scan_csv(path).select(pl.len()).collect(engine="streaming").item() for split, path in paths.items()}
    for split, path in paths.items():
        split_header = pl.scan_csv(path).collect_schema().names()
        stat = path.stat()
        inventory_rows.append({
            "scenario": scenario_key,
            "split": split,
            "path": str(path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "rows": row_counts[split],
            "columns": len(split_header),
            "ordered_schema_sha256": hashlib.sha256("\\n".join(split_header).encode("utf-8")).hexdigest(),
        })
    scenario_paths[scenario_key] = paths
    schema_rows.append({"scenario": scenario_key, "sentinel_features": len(sentinel), "alpha_features": len(alpha), **{f"{s}_rows": row_counts[s] for s in row_counts}})
schema_table = pd.DataFrame(schema_rows)
write_json({"protocol_version": PROTOCOL_VERSION, "files": inventory_rows}, REPORT_ROOT / "input_inventory.json")
display(schema_table)'''),
        _new_cell("markdown", "## Current leakage\n\nQuantify physical parcel overlap in the authoritative parcel-year splits before changing them."),
        _new_cell("code", '''overlap_rows = []
for scenario_key, paths in scenario_paths.items():
    metadata = {split: load_split_metadata(path, split, cache_dir=METADATA_CACHE) for split, path in paths.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        left_ids = set(metadata[left].parcel_id)
        right_ids = set(metadata[right].parcel_id)
        overlap_rows.append({"scenario": scenario_key, "pair": f"{left}_vs_{right}", "parcel_overlap": len(left_ids & right_ids)})
    del metadata
current_overlap = pd.DataFrame(overlap_rows)
current_overlap.to_csv(REPORT_ROOT / "current_physical_parcel_overlap.csv", index=False)
display(current_overlap)'''),
        _new_cell("markdown", "## Parcel-disjoint manifests\n\nKeep each original test fixed; purge its parcel IDs from development and regroup the remaining development parcels."),
        _new_cell("code", '''manifest_paths = {}
leaky_paths = {}
summary_rows = []
purge_rows = []
match_rows = []
for scenario_key, paths in scenario_paths.items():
    metadata = {split: load_split_metadata(path, split, cache_dir=METADATA_CACHE) for split, path in paths.items()}
    original_dev_rows = len(metadata["train"]) + len(metadata["val"])
    val_fraction = len(metadata["val"]) / original_dev_rows
    manifest = build_fixed_test_manifest(metadata["train"], metadata["val"], metadata["test"], scenario=scenario_key, val_fraction=val_fraction, seed=SEED)
    assert_manifest_contract(manifest, fixed_test=metadata["test"], expected_class_order=CLASS_ORDER[scenario_key])
    manifest_path = MANIFEST_ROOT / f"{scenario_key}_manifest.csv.gz"
    manifest.to_csv(manifest_path, index=False, compression="gzip")
    manifest_paths[scenario_key] = manifest_path

    # Arm B: same fixed test, leakage intact, development shrunk to arm C's
    # per-(year, crop) row counts.  Without it, a drop in arm C cannot be told
    # apart from the effect of simply training on less data.
    leaky, matching_audit = build_size_matched_leaky_manifest(
        metadata["train"], metadata["val"], metadata["test"], manifest,
        scenario=scenario_key, seed=SEED,
    )
    leaky_path = LEAKY_MANIFEST_ROOT / f"{scenario_key}_manifest.csv.gz"
    leaky.to_csv(leaky_path, index=False, compression="gzip")
    leaky_paths[scenario_key] = leaky_path
    matching_audit.to_csv(LEAKY_MANIFEST_ROOT / f"{scenario_key}_size_match_audit.csv", index=False)
    match_rows.append(size_match_quality(manifest, leaky, scenario=scenario_key))

    # How much development data the purge costs is the confound itself; it is
    # reported per scenario because it is known to differ by an order of
    # magnitude between the spatial and the temporal protocol.
    original_dev_parcels = pd.concat([metadata["train"], metadata["val"]]).parcel_id.astype(str).nunique()
    kept = manifest.query("control_split in ['train', 'val']").parcel_id.astype(str).nunique()
    purge_rows.append({
        "scenario": scenario_key,
        # A protocol whose development pool never revisits a test parcel has no
        # leakage to measure; arm B then coincides with arm C by construction.
        "leakage_channel": matching_audit["leakage_channel"].iloc[0],
        "recurrent_parcels_in_pool": int(matching_audit["pool_recurrent_parcels"].iloc[0]),
        "original_development_rows": original_dev_rows,
        "original_development_parcels": int(original_dev_parcels),
        "retained_development_parcels": int(kept),
        "purged_development_parcels": int(original_dev_parcels - kept),
        "purged_parcel_share": float(1 - kept / original_dev_parcels),
    })

    for arm, frame_ in (("parcel_disjoint", manifest), ("size_matched_leaky", leaky)):
        for split in ("train", "val", "test", "excluded"):
            part = frame_.query("control_split == @split")
            summary_rows.append({"scenario": scenario_key, "arm": arm, "split": split, "rows": len(part), "parcels": part.parcel_id.nunique(), "classes": part[TARGET_COL].nunique()})
    del metadata, manifest, leaky
split_summary = pd.DataFrame(summary_rows)
split_summary.to_csv(REPORT_ROOT / "parcel_disjoint_split_summary.csv", index=False)
display(split_summary)

purge_cost = pd.DataFrame(purge_rows)
purge_cost.to_csv(REPORT_ROOT / "purge_cost_confound.csv", index=False)
print("Development parcels lost to the purge -- this is why arm B exists.")
print("Where leakage_channel is 'absent_in_source' there is no leakage to remove,")
print("so arm B equals arm C and the leakage effect is zero by construction.")
display(purge_cost)

size_match = pd.concat(match_rows, ignore_index=True)
size_match.to_csv(REPORT_ROOT / "size_match_quality.csv", index=False)
if not bool(size_match.development_rows_match.all()):
    raise ProtocolError("Arm B did not match arm A development size; see size_match_quality.csv")
display(size_match)'''),
        _new_cell("markdown", "## Fail-fast contracts\n\nZero parcel overlap, fixed-test identity, feature counts, class coverage, and S3 year 2024 are mandatory."),
        _new_cell("code", '''contract_rows = []
for scenario_key in manifest_paths:
  for arm, registry in (("parcel_disjoint", manifest_paths), ("size_matched_leaky", leaky_paths)):
    manifest = pd.read_csv(registry[scenario_key])
    included = manifest.query("control_split != 'excluded'")
    split_sets = {split: set(included.query("control_split == @split").parcel_id) for split in ("train", "val", "test")}
    # train/val must be disjoint in both arms; dev/test overlap is forbidden in
    # arm C and *required* in arm B, which is the factor under test.
    if split_sets["train"] & split_sets["val"]:
        raise ProtocolError(f"{scenario_key}/{arm}: train and val share parcels")
    dev_test = (split_sets["train"] | split_sets["val"]) & split_sets["test"]
    if arm == "parcel_disjoint" and dev_test:
        raise ProtocolError(f"{scenario_key}: physical parcel overlap={len(dev_test)}")
    # Only a fault when the source offered recurrent parcels and the sampling
    # missed them all. Where the pool has none, arm B equals arm C and the
    # leakage effect is zero by construction, which is a result to report.
    channel = (manifest["leakage_channel"].iloc[0]
               if "leakage_channel" in manifest.columns else "open")
    if arm == "size_matched_leaky" and not dev_test and channel == "open":
        raise ProtocolError(
            f"{scenario_key}: the source pool has recurrent parcels but the leaky "
            "arm sampled none of them")
    overlaps = len(dev_test)
    test_part = included.query("control_split == 'test'")
    if scenario_key == "S3_Temporal" and set(test_part.year) != {2024}:
        raise ProtocolError("S3 temporal test is not exclusively 2024")
    retained_test = test_part.loc[test_part[TARGET_COL].isin(CLASS_ORDER[scenario_key])].copy()
    reference_path = REFERENCE_E05_ROOT / scenario_key / "diagnostics/e05_test_meta_context.csv.gz"
    if not reference_path.exists():
        raise FileNotFoundError(f"Missing authoritative E05 context: {reference_path}")
    reference_test = pd.read_csv(reference_path, usecols=["parcel_id", "year", TARGET_COL])
    test_key_sha256 = ordered_key_hash(retained_test)
    test_label_sha256 = ordered_label_hash(retained_test)
    reference_key_sha256 = ordered_key_hash(reference_test)
    reference_label_sha256 = ordered_label_hash(reference_test)
    if test_key_sha256 != reference_key_sha256 or test_label_sha256 != reference_label_sha256:
        raise ProtocolError(f"{scenario_key}/{arm}: fixed test differs from authoritative E05 context")
    contract_rows.append({
        "scenario": scenario_key,
        "arm": arm,
        "leakage_channel": channel if arm == "size_matched_leaky" else "n/a",
        "development_test_parcel_overlap": overlaps,
        "retained_test_rows": len(retained_test),
        "test_key_sha256": test_key_sha256,
        "test_label_sha256": test_label_sha256,
        "reference_key_sha256": reference_key_sha256,
        "reference_label_sha256": reference_label_sha256,
        "status": "PASS",
    })
    del manifest, included
contracts = pd.DataFrame(contract_rows)
contracts.to_csv(REPORT_ROOT / "preflight_contracts.csv", index=False)
display(contracts)'''),
        _new_cell("markdown", "## Materialization gate\n\nFull feature CSVs are written only when `P1_MATERIALIZE=1`, after the preflight tables have been reviewed."),
        _new_cell("code", '''if P1_MATERIALIZE:
    for scenario_key, paths in scenario_paths.items():
        for arm, root, registry in (
            ("parcel_disjoint", PREPARED_ROOT, manifest_paths),
            ("size_matched_leaky", LEAKY_PREPARED_ROOT, leaky_paths),
        ):
            if arm not in P1_ARMS:
                continue
            destination = root / SCENARIOS[scenario_key]
            if materialization_is_complete(destination):
                print(scenario_key, arm, "already materialized, skipping")
                continue
            # parcel_id must stay a string: read_csv would otherwise infer a
            # number here and nothing would match the normalized source rows.
            manifest = pd.read_csv(registry[scenario_key], dtype={"parcel_id": "string"})
            outputs = materialize_control_splits(
                paths, manifest, destination,
                allow_test_parcel_reuse=(arm == "size_matched_leaky"),
            )
            print(scenario_key, arm, outputs)
            del manifest
else:
    print("PREFLIGHT ONLY: no full feature CSV has been materialized.")

success = {
    "protocol_version": PROTOCOL_VERSION,
    "status": "PASS",
    "materialized": bool(P1_MATERIALIZE),
    "arms": list(P1_ARMS) if P1_MATERIALIZE else [],
    "manifest_arms": ["parcel_disjoint", "size_matched_leaky"],
    "scenarios": contracts.to_dict("records"),
    "purge_cost_confound": purge_cost.to_dict("records"),
    "size_match_quality": size_match.to_dict("records"),
}
write_json(success, REPORT_ROOT / "PREFLIGHT_SUCCESS.json")
print("P1 PREFLIGHT PASS")'''),
        _new_cell("markdown", """## GPU-server handoff

1. Retrieve `preflight_contracts.csv`, `parcel_disjoint_split_summary.csv`, and
   the three compressed manifests.
2. Review exclusions and all hashes.
3. Re-run with `P1_MATERIALIZE=1` only after approval.
4. Execute the E05 clone only after all six prepared files exist.
"""),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "p1_protocol_version": PROTOCOL_VERSION,
            "notebook_role": "preflight",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return _write_notebook(notebook, destination / "00_P1_lineage_and_split_audit.ipynb")


def build_analysis_notebook(destination: Path) -> Path:
    cells = [
        _new_cell("markdown", """# P1 — Crop-duration analysis

## Scientific question

Does the fusion gain survive parcel-disjoint evaluation, and is its change
different for annual and permanent crops? Grapes are reported explicitly.

Three arms score the identical test rows in the identical order: the canonical
campaign, a size-matched arm that keeps the leakage channel open, and the
parcel-disjoint control.  The difference between the last two is the leakage
estimate; the difference between the first two is the price of the smaller
training set that purging necessarily imposes.
"""),
        _new_cell("markdown", "## Completion gate\n\nOnly complete original and parcel-disjoint E05/E07 outputs plus the audited manifests are accepted."),
        _new_cell("code", '''import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EXPERIMENT_DIR = Path.cwd().resolve()
if not (EXPERIMENT_DIR / "parcel_disjoint_protocol.py").exists():
    for candidate in (Path.cwd().resolve(), *Path.cwd().resolve().parents):
        possible = candidate / "notebooks" / "controls" / "1_parcel_disjoint_leakage_control"
        if (possible / "parcel_disjoint_protocol.py").exists():
            EXPERIMENT_DIR = possible
            break
if str(EXPERIMENT_DIR) not in sys.path:
    sys.path.insert(0, str(EXPERIMENT_DIR))
from parcel_disjoint_protocol import *

PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
P1_ROOT = PROJECT_ROOT / "output/experiments/P1_parcel_disjoint_leakage_control"
# Three arms, one fixed test.  "original" is the canonical campaign.
E05_ROOTS = {
    "original": PROJECT_ROOT / "output/experiments/E05_contextual_meta_learner_benchmark_clean_taxonomy",
    "size_matched_leaky": PROJECT_ROOT / "output/experiments/P1_E05_size_matched_leaky_control",
    "parcel_disjoint": PROJECT_ROOT / "output/experiments/P1_E05_parcel_disjoint_control",
}
E07_ROOTS = {
    "original": PROJECT_ROOT / "output/experiments/E07_regularized_dynamic_ensembler_clean_taxonomy",
    "size_matched_leaky": PROJECT_ROOT / "output/experiments/P1_E07_router_size_matched_leaky",
    "parcel_disjoint": PROJECT_ROOT / "output/experiments/P1_E07_router_parcel_disjoint",
}
ARM_ORDER = ("original", "size_matched_leaky", "parcel_disjoint")
MANIFEST_ROOT = P1_ROOT / "manifests/paired_fixed_test"
ANALYSIS_ROOT = P1_ROOT / "crop_duration_analysis"
ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
SCENARIOS = tuple(CLASS_ORDER)

required = []
for scenario in SCENARIOS:
    required.append(MANIFEST_ROOT / f"{scenario}_manifest.csv.gz")
    for arm in ARM_ORDER:
        required += [
            E05_ROOTS[arm] / scenario / "predictions/preds_sentinel_test.csv",
            E05_ROOTS[arm] / scenario / "predictions/preds_meta_fusion_test.csv",
            E05_ROOTS[arm] / scenario / "diagnostics/e05_test_meta_context.csv.gz",
            E07_ROOTS[arm] / scenario / "predictions/e07_selected_test_routing.csv.gz",
        ]
missing = [str(path) for path in required if not path.exists()]
if missing:
    raise FileNotFoundError("Incomplete reference/control outputs; analysis is blocked:\\n" + "\\n".join(missing))
print("Completion gate PASS")'''),
        _new_cell("markdown", "## Per-crop results\n\nPrecision, recall, F1, support, and fusion-minus-Sentinel F1 are computed for every retained crop, for original and parcel-disjoint E05/E07 executions."),
        _new_cell("code", '''def e05_crop_table(root, scenario, analysis_id):
    run = root / scenario
    sentinel = pd.read_csv(run / "predictions/preds_sentinel_test.csv")
    fusion = pd.read_csv(run / "predictions/preds_meta_fusion_test.csv")
    context = pd.read_csv(
        run / "diagnostics/e05_test_meta_context.csv.gz",
        usecols=["parcel_id", "year", TARGET_COL, "true_label"],
    )
    if len(sentinel) != len(fusion) or len(sentinel) != len(context):
        raise ProtocolError(f"{analysis_id}/{scenario}: prediction/context row counts differ")
    if not np.array_equal(sentinel.true_label.to_numpy(), fusion.true_label.to_numpy()):
        raise ProtocolError(f"{analysis_id}/{scenario}: Sentinel/fusion labels differ")
    sent_cols = sorted(
        [c for c in sentinel if c.startswith("prob_sentinel_class_")],
        key=lambda c: int(c.rsplit("_", 1)[1]),
    )
    table = per_crop_gain_table(
        y_true=sentinel.true_label,
        sentinel_pred=sentinel[sent_cols].to_numpy().argmax(axis=1),
        fusion_pred=fusion["pred_meta_fusion"].to_numpy(dtype=int),
        class_order=CLASS_ORDER[scenario],
    )
    table.insert(0, "analysis_id", analysis_id)
    table.insert(0, "scenario", scenario)
    return table, context


def e07_crop_table(root, scenario, analysis_id, expected_context):
    routing = pd.read_csv(root / scenario / "predictions/e07_selected_test_routing.csv.gz")
    required_columns = {
        "parcel_id", "year", "true_label", "sentinel_prediction",
        "selected_router_prediction",
    }
    missing_columns = sorted(required_columns - set(routing.columns))
    if missing_columns:
        raise ProtocolError(f"{analysis_id}/{scenario}: missing E07 columns {missing_columns}")
    if len(routing) != len(expected_context):
        raise ProtocolError(f"{analysis_id}/{scenario}: E07/context row counts differ")
    if ordered_key_hash(routing) != ordered_key_hash(expected_context):
        raise ProtocolError(f"{analysis_id}/{scenario}: E07 keys differ from E05 context")
    if not np.array_equal(routing.true_label.to_numpy(), expected_context.true_label.to_numpy()):
        raise ProtocolError(f"{analysis_id}/{scenario}: E07 labels differ from E05 context")
    table = per_crop_gain_table(
        y_true=routing.true_label,
        sentinel_pred=routing.sentinel_prediction,
        fusion_pred=routing.selected_router_prediction,
        class_order=CLASS_ORDER[scenario],
    )
    table.insert(0, "analysis_id", analysis_id)
    table.insert(0, "scenario", scenario)
    return table


crop_tables = []
for scenario in SCENARIOS:
    manifest = pd.read_csv(MANIFEST_ROOT / f"{scenario}_manifest.csv.gz")
    scenario_classes = list(CLASS_ORDER[scenario])
    fixed_test = manifest.query("control_split == 'test' and label_original_meta_sent in @scenario_classes")
    for arm in ARM_ORDER:
        e05_table, context = e05_crop_table(E05_ROOTS[arm], scenario, f"{arm}_e05_meta")
        # Every arm must score the identical test rows in the identical order,
        # or the three are not paired and no difference between them is a
        # measurement of anything.
        if ordered_key_hash(context) != ordered_key_hash(fixed_test):
            raise ProtocolError(f"{scenario}/{arm}: E05 context differs from the fixed test")
        if ordered_label_hash(context) != ordered_label_hash(fixed_test):
            raise ProtocolError(f"{scenario}/{arm}: E05 labels differ from the fixed test")
        e07_table = e07_crop_table(E07_ROOTS[arm], scenario, f"{arm}_e07_router", context)
        for table in (e05_table, e07_table):
            table.insert(1, "arm", arm)
        crop_tables.extend([e05_table, e07_table])
        del context
    del manifest, fixed_test

per_crop = pd.concat(crop_tables, ignore_index=True)
per_crop.to_csv(ANALYSIS_ROOT / "p1_per_crop_metrics.csv", index=False)
display(per_crop)

per_crop["model_family"] = np.where(
    per_crop.analysis_id.str.endswith("_e05_meta"), "E05_meta", "E07_router"
)

# The support must be identical across arms: the test never changed, so a
# difference here would mean the arms are not scoring the same rows.
support = per_crop.pivot_table(
    index=["scenario", "model_family", "crop_id"], columns="arm", values="support"
)
if not support.nunique(axis=1).eq(1).all():
    raise ProtocolError("Test support differs between arms despite a fixed test")

# A - B - C decomposition of the crop-level fusion gain.
gain_comparison = leakage_decomposition(
    per_crop, value_column="fusion_minus_sentinel_f1"
).merge(
    per_crop.loc[per_crop.arm == "original", ["scenario", "model_family", "crop_id", "crop_name", "duration_group", "support"]],
    on=["scenario", "model_family", "crop_id"],
    validate="one_to_one",
)
gain_comparison.to_csv(ANALYSIS_ROOT / "p1_leakage_decomposition.csv", index=False)
display(gain_comparison)

# The headline number, aggregated per scenario and model.
headline = (
    gain_comparison.groupby(["scenario", "model_family"], as_index=False)
    .agg(
        original_mean_crop_f1_gain=("original", "mean"),
        size_matched_mean_crop_f1_gain=("size_matched_leaky", "mean"),
        parcel_disjoint_mean_crop_f1_gain=("parcel_disjoint", "mean"),
        size_effect=("size_effect", "mean"),
        leakage_effect=("leakage_effect", "mean"),
        naive_two_arm_effect=("naive_two_arm_effect", "mean"),
    )
)
headline["share_of_naive_effect_that_is_training_size"] = (
    headline.size_effect.abs() / (headline.size_effect.abs() + headline.leakage_effect.abs())
)
headline.to_csv(ANALYSIS_ROOT / "p1_leakage_headline.csv", index=False)

# Absolute levels per arm, not only the gain.  The decomposition answers the
# reviewer, but the manuscript table needs the Macro-F1 each model actually
# reached in each arm, and the residual-error scale the paper reports.
# Macro-F1 is the unweighted mean of the per-crop F1, which is exactly what
# per_crop holds, so no prediction has to be re-scored here.
macro = (
    per_crop.groupby(["scenario", "arm", "model_family"], as_index=False)
    .agg(
        sentinel_macro_f1=("sentinel_f1", "mean"),
        fusion_macro_f1=("fusion_f1", "mean"),
        crops_observed=("support", lambda s: int((s > 0).sum())),
    )
)
macro["delta_macro_f1"] = macro.fusion_macro_f1 - macro.sentinel_macro_f1
# Relative reduction in residual Macro-F1 error, as defined in the manuscript.
macro["rer_percent"] = 100 * macro.delta_macro_f1 / (1 - macro.sentinel_macro_f1)
macro["arm"] = pd.Categorical(macro["arm"], categories=list(ARM_ORDER), ordered=True)
macro = macro.sort_values(["scenario", "model_family", "arm"]).reset_index(drop=True)
macro.to_csv(ANALYSIS_ROOT / "p1_macro_f1_by_arm.csv", index=False)

# The Sentinel expert is retrained in every arm too, so its own level moves.
# Reporting it explicitly stops anyone reading a drop in the fused score as a
# fusion effect when the reference underneath it also fell.
print("Sentinel-2 reference level per arm (it is retrained in each arm as well):")
display(macro.pivot_table(index=["scenario", "model_family"], columns="arm",
                          values="sentinel_macro_f1", observed=True))
display(macro)
print("Negative leakage_effect = the fusion gain shrinks once test parcels are withheld.")
display(headline)'''),
        _new_cell("markdown", "## Annual versus permanent crops\n\nGroup summaries are unweighted macro-averages over observed crop-level metrics; they are not pooled sample metrics."),
        _new_cell("code", '''duration_rows = []
for (scenario, analysis_id), table in per_crop.groupby(["scenario", "analysis_id"], sort=False):
    summary = duration_group_summary(table)
    summary.insert(0, "scenario", scenario)
    summary.insert(1, "analysis_id", analysis_id)
    duration_rows.append(summary)
duration_summary = pd.concat(duration_rows, ignore_index=True)
duration_summary.to_csv(ANALYSIS_ROOT / "p1_annual_vs_permanent.csv", index=False)
display(duration_summary)

duration_change = (
    gain_comparison.groupby(["scenario", "model_family", "duration_group"], as_index=False)
    .agg(
        n_crops=("crop_id", "size"),
        original_mean_crop_f1_gain=("original", "mean"),
        size_matched_mean_crop_f1_gain=("size_matched_leaky", "mean"),
        parcel_disjoint_mean_crop_f1_gain=("parcel_disjoint", "mean"),
        size_effect=("size_effect", "mean"),
        leakage_effect=("leakage_effect", "mean"),
        naive_two_arm_effect=("naive_two_arm_effect", "mean"),
    )
)
duration_change.to_csv(ANALYSIS_ROOT / "p1_duration_gain_change.csv", index=False)
display(duration_change)

fig, ax = plt.subplots(figsize=(10.5, 5.2))
plot_data = duration_change.assign(
    scenario_model=lambda d: d["scenario"] + " / " + d["model_family"]
)
pivot = plot_data.pivot(
    index="scenario_model", columns="duration_group",
    values="leakage_effect"
)
pivot.plot(kind="bar", ax=ax, color={"annual": "#4C78A8", "permanent": "#F58518"})
ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("Leakage effect on the mean crop-level fusion gain (B to C)")
ax.set_xlabel("")
ax.set_title("Effect of parcel-disjoint control by crop duration")
ax.legend(title="Crop duration")
fig.tight_layout()
fig.savefig(ANALYSIS_ROOT / "p1_duration_gain_change.png", dpi=220)
fig.savefig(ANALYSIS_ROOT / "p1_duration_gain_change.pdf")
plt.show()'''),
        _new_cell("markdown", "## Grapes\n\nGrapes (`crop_id=330`) are shown separately because this is the reviewer-motivated permanent-crop control."),
        _new_cell("code", '''grapes = gain_comparison.query("crop_id == 330").copy()
if len(grapes) != len(SCENARIOS) * 2:
    raise ProtocolError("Expected one grape comparison per scenario and model family")
grapes.to_csv(ANALYSIS_ROOT / "p1_grapes.csv", index=False)
display(grapes)'''),
        _new_cell("markdown", "## Takeaways\n\nInterpretation is written only after the executed tables return from the GPU server. No unexecuted value is promoted to a manuscript claim."),
        _new_cell("code", '''write_json(
    {
        "protocol_version": PROTOCOL_VERSION,
        "status": "PASS",
        "per_crop_rows": len(per_crop),
        "gain_comparison_rows": len(gain_comparison),
        "grape_rows": len(grapes),
        "arms": list(ARM_ORDER),
        "files": [
            "p1_per_crop_metrics.csv",
            "p1_leakage_decomposition.csv",
            "p1_leakage_headline.csv",
            "p1_macro_f1_by_arm.csv",
            "p1_annual_vs_permanent.csv",
            "p1_duration_gain_change.csv",
            "p1_grapes.csv",
        ],
    },
    ANALYSIS_ROOT / "ANALYSIS_SUCCESS.json",
)
print("P1 crop-duration analysis PASS")'''),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "p1_protocol_version": PROTOCOL_VERSION,
            "notebook_role": "analysis",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return _write_notebook(notebook, destination / "03_P1_crop_duration_analysis.ipynb")


def build_all(project_root: Path | str, destination: Path | str | None = None) -> dict[str, Path]:
    project_root = Path(project_root).resolve()
    destination = Path(destination).resolve() if destination else MODULE_DIR
    destination.mkdir(parents=True, exist_ok=True)
    audit = build_audit_notebook(destination)
    e05, e05_receipt = build_e05_clone(project_root, destination)
    e07, e07_script, e07_receipt = build_e07_clone(project_root, destination)
    analysis = build_analysis_notebook(destination)
    return {
        "audit_notebook": audit,
        "e05_notebook": e05,
        "e05_receipt": e05_receipt,
        "e07_notebook": e07,
        "e07_script": e07_script,
        "e07_receipt": e07_receipt,
        "analysis_notebook": analysis,
    }


if __name__ == "__main__":
    root = MODULE_DIR.parents[2]
    for name, path in build_all(root).items():
        print(f"{name}: {path}")
