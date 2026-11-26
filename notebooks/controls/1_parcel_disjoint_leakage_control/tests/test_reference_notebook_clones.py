from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE.parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[2]
BUILDER_PATH = EXPERIMENT_DIR / "build_reference_notebooks.py"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_reference_notebooks", BUILDER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_notebook(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["nbformat"] == 4
    assert isinstance(payload["cells"], list)
    return payload


def test_e05_clone_changes_only_approved_cells(tmp_path):
    builder = load_builder()
    outputs = builder.build_all(PROJECT_ROOT, destination=tmp_path)
    source = read_notebook(PROJECT_ROOT / "notebooks/03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb")
    generated = read_notebook(outputs["e05_notebook"])

    assert generated["metadata"]["p1_protocol_version"] == builder.PROTOCOL_VERSION
    assert generated["metadata"]["source_notebook"].endswith(
        "03_E05_contextual_meta_learner_benchmark_clean_taxonomy.ipynb"
    )
    assert generated["cells"][0]["cell_type"] == "markdown"
    assert "REFERENCE CLONE" in "".join(generated["cells"][0]["source"])

    receipt = json.loads(outputs["e05_receipt"].read_text(encoding="utf-8"))
    assert set(receipt["changed_source_cells"]).issubset({2, 4, 7, 15, 20, 24})
    changed = set(receipt["changed_source_cells"])
    for source_index, source_cell in enumerate(source["cells"]):
        generated_cell = generated["cells"][source_index + 1]
        if source_index not in changed:
            assert generated_cell["source"] == source_cell["source"]

    joined = "\n".join("".join(cell["source"]) for cell in generated["cells"] if cell["cell_type"] == "code")
    assert "train_test_split(idx_all" not in "".join(generated["cells"][25]["source"])
    assert "grouped_meta_split_indices" in "".join(generated["cells"][25]["source"])
    assert "P1_CLASS_ORDER" in "".join(generated["cells"][16]["source"])
    assert "P1_CLASS_ORDER" in "".join(generated["cells"][21]["source"])
    assert "P1_E05_parcel_disjoint_control" in joined
    assert "P1_PREPARED_DATA_ROOT" in joined


def test_e07_clone_uses_local_grouped_script_and_new_e05_outputs(tmp_path):
    builder = load_builder()
    outputs = builder.build_all(PROJECT_ROOT, destination=tmp_path)
    notebook = read_notebook(outputs["e07_notebook"])
    joined = "\n".join("".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code")
    script = outputs["e07_script"].read_text(encoding="utf-8")

    assert "run_e07_parcel_disjoint" in joined
    assert "P1_E07_router_parcel_disjoint" in joined
    assert "P1_E05_parcel_disjoint_control" in joined
    assert "grouped_meta_split_indices" in script
    assert "meta_fit, meta_select = train_test_split(" not in script


def test_generated_notebooks_have_required_readable_chapters(tmp_path):
    builder = load_builder()
    outputs = builder.build_all(PROJECT_ROOT, destination=tmp_path)
    for key in ("audit_notebook", "e05_notebook", "e07_notebook", "analysis_notebook"):
        read_notebook(outputs[key])

    audit = read_notebook(outputs["audit_notebook"])
    audit_markdown = "\n".join("".join(cell["source"]) for cell in audit["cells"] if cell["cell_type"] == "markdown")
    audit_code = "\n".join("".join(cell["source"]) for cell in audit["cells"] if cell["cell_type"] == "code")
    assert "scenario_data = {}" not in audit_code
    assert "manifests = {}" not in audit_code
    assert "del metadata" in audit_code
    assert "REFERENCE_E05_ROOT" in audit_code
    assert "reference_key_sha256" in audit_code
    assert "input_inventory.json" in audit_code
    for chapter in (
        "Scientific objective",
        "Authoritative lineage",
        "Configuration",
        "Input schema",
        "Current leakage",
        "Parcel-disjoint manifests",
        "Fail-fast contracts",
        "Materialization gate",
        "GPU-server handoff",
    ):
        assert chapter in audit_markdown

    analysis = read_notebook(outputs["analysis_notebook"])
    analysis_markdown = "\n".join(
        "".join(cell["source"]) for cell in analysis["cells"] if cell["cell_type"] == "markdown"
    )
    for chapter in (
        "Scientific question",
        "Completion gate",
        "Per-crop results",
        "Annual versus permanent crops",
        "Grapes",
        "Takeaways",
    ):
        assert chapter in analysis_markdown


def test_analysis_compares_reference_and_control_for_e05_and_e07(tmp_path):
    builder = load_builder()
    outputs = builder.build_all(PROJECT_ROOT, destination=tmp_path)
    analysis = read_notebook(outputs["analysis_notebook"])
    code = "\n".join(
        "".join(cell["source"])
        for cell in analysis["cells"]
        if cell["cell_type"] == "code"
    )

    # All three arms must be wired for both model families, and the notebook
    # must report the decomposition rather than the raw two-arm difference.
    assert "E05_ROOTS" in code and "E07_ROOTS" in code
    for arm in ("original", "size_matched_leaky", "parcel_disjoint"):
        assert f'"{arm}"' in code
    assert "leakage_decomposition" in code
    assert "leakage_effect" in code
    assert "size_effect" in code
    assert "gain_change_after_parcel_control" not in code


def test_analysis_notebook_executes_top_to_bottom_on_synthetic_outputs(tmp_path, monkeypatch):
    builder = load_builder()
    project = tmp_path / "synthetic_project"
    experiment = project / "notebooks/controls/1_parcel_disjoint_leakage_control"
    experiment.mkdir(parents=True)
    shutil.copy2(EXPERIMENT_DIR / "parcel_disjoint_protocol.py", experiment)
    notebook_path = builder.build_analysis_notebook(experiment)

    spec = importlib.util.spec_from_file_location(
        "synthetic_protocol", experiment / "parcel_disjoint_protocol.py"
    )
    protocol = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(protocol)

    def arm_prediction(arm, y_true, sentinel_pred):
        """Fusion output per arm, degrading from A to C.

        The gain must differ between all three arms, otherwise the test would
        pass even if the decomposition collapsed two of them together.
        """

        n = len(y_true)
        pred = y_true.copy()
        # Misclassify one more crop with every step away from the canonical arm,
        # so A, B and C have three distinct per-crop F1 profiles.
        if arm == "size_matched_leaky":
            pred[-1] = (y_true[-1] + 1) % n
        elif arm == "parcel_disjoint":
            pred[-1] = (y_true[-1] + 1) % n
            pred[-2] = (y_true[-2] + 1) % n
        return pred

    output_root = project / "output/experiments"
    p1_root = output_root / "P1_parcel_disjoint_leakage_control"
    manifest_root = p1_root / "manifests/paired_fixed_test"
    manifest_root.mkdir(parents=True)
    # Three arms, so the synthetic fixture can exercise the decomposition.
    e05_roots = {
        "original": output_root / "E05_contextual_meta_learner_benchmark_clean_taxonomy",
        "size_matched_leaky": output_root / "P1_E05_size_matched_leaky_control",
        "parcel_disjoint": output_root / "P1_E05_parcel_disjoint_control",
    }
    e07_roots = {
        "original": output_root / "E07_regularized_dynamic_ensembler_clean_taxonomy",
        "size_matched_leaky": output_root / "P1_E07_router_size_matched_leaky",
        "parcel_disjoint": output_root / "P1_E07_router_parcel_disjoint",
    }

    for scenario, class_order in protocol.CLASS_ORDER.items():
        n = len(class_order)
        parcel_ids = [f"{scenario}_p{i}" for i in range(n)]
        years = [2024] * n
        y_true = np.arange(n, dtype=int)
        manifest = pd.DataFrame(
            {
                "parcel_id": parcel_ids,
                "year": years,
                protocol.TARGET_COL: list(class_order),
                "control_split": ["test"] * n,
            }
        )
        manifest.to_csv(
            manifest_root / f"{scenario}_manifest.csv.gz",
            index=False,
            compression="gzip",
        )
        context = manifest[["parcel_id", "year", protocol.TARGET_COL]].assign(
            true_label=y_true
        )

        sentinel_pred = y_true.copy()
        sentinel_pred[0] = 1
        probabilities = np.eye(n, dtype=float)[sentinel_pred]
        sentinel = pd.DataFrame(
            probabilities,
            columns=[f"prob_sentinel_class_{i}" for i in range(n)],
        ).assign(true_label=y_true)

        for regime, root in e05_roots.items():
            pred_dir = root / scenario / "predictions"
            diag_dir = root / scenario / "diagnostics"
            pred_dir.mkdir(parents=True)
            diag_dir.mkdir(parents=True)
            sentinel.to_csv(pred_dir / "preds_sentinel_test.csv", index=False)
            fusion_pred = arm_prediction(regime, y_true, sentinel_pred)
            pd.DataFrame(
                {"true_label": y_true, "pred_meta_fusion": fusion_pred}
            ).to_csv(pred_dir / "preds_meta_fusion_test.csv", index=False)
            context.to_csv(
                diag_dir / "e05_test_meta_context.csv.gz",
                index=False,
                compression="gzip",
            )

        for regime, root in e07_roots.items():
            pred_dir = root / scenario / "predictions"
            pred_dir.mkdir(parents=True)
            router_pred = arm_prediction(regime, y_true, sentinel_pred)
            pd.DataFrame(
                {
                    "parcel_id": parcel_ids,
                    "year": years,
                    "true_label": y_true,
                    "sentinel_prediction": sentinel_pred,
                    "selected_router_prediction": router_pred,
                }
            ).to_csv(
                pred_dir / "e07_selected_test_routing.csv.gz",
                index=False,
                compression="gzip",
            )

    monkeypatch.setenv("MPLBACKEND", "Agg")
    notebook = read_notebook(notebook_path)
    namespace = {"display": lambda *args, **kwargs: None}
    previous = Path.cwd()
    try:
        os.chdir(experiment)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"analysis_cell_{index}", "exec"), namespace)
    finally:
        os.chdir(previous)

    analysis_root = p1_root / "crop_duration_analysis"
    comparison = pd.read_csv(analysis_root / "p1_leakage_decomposition.csv")
    assert len(comparison) == 3 * 2 * 10

    # The three arms must stay distinguishable end to end.  The synthetic
    # fixture degrades the fusion output from A to B to C, so both effects must
    # come out negative and the naive two-arm number must be their sum.
    assert (comparison["size_effect"] < 0).any()
    assert (comparison["leakage_effect"] < 0).any()
    assert np.allclose(
        comparison["naive_two_arm_effect"],
        comparison["size_effect"] + comparison["leakage_effect"],
    )

    headline = pd.read_csv(analysis_root / "p1_leakage_headline.csv")
    assert len(headline) == 3 * 2
    # The whole point of arm B: part of the naive drop is not leakage.
    assert (headline["share_of_naive_effect_that_is_training_size"] > 0).all()
    assert (analysis_root / "ANALYSIS_SUCCESS.json").exists()


def test_audit_notebook_executes_metadata_preflight_on_synthetic_v3(tmp_path, monkeypatch):
    pytest.importorskip("polars")
    builder = load_builder()
    project = tmp_path / "synthetic_project"
    experiment = project / "notebooks/controls/1_parcel_disjoint_leakage_control"
    experiment.mkdir(parents=True)
    shutil.copy2(EXPERIMENT_DIR / "parcel_disjoint_protocol.py", experiment)
    notebook_path = builder.build_audit_notebook(experiment)

    spec = importlib.util.spec_from_file_location(
        "synthetic_protocol", experiment / "parcel_disjoint_protocol.py"
    )
    protocol = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(protocol)

    scenario_names = {
        "S1_Regional": "Escenario_1_Regional",
        "S2_Spatial": "Escenario_2_Spatial",
        "S3_Temporal": "Escenario_3_Temporal",
    }
    data_root = project / "data/02_processed_v3_clean_taxonomy"
    reference_root = (
        project
        / "output/experiments/E05_contextual_meta_learner_benchmark_clean_taxonomy"
    )
    sentinel_columns = [f"s{i:03d}_vec_sent" for i in range(312)]
    alpha_columns = [f"a{i:03d}_vec_alph" for i in range(128)]
    feature_values = {column: 0.0 for column in sentinel_columns + alpha_columns}

    for scenario, scenario_name in scenario_names.items():
        class_order = protocol.CLASS_ORDER[scenario]
        scenario_dir = data_root / scenario_name
        scenario_dir.mkdir(parents=True)
        split_rows = {"train": [], "val": [], "test": []}
        for class_index, crop_id in enumerate(class_order):
            for group_index in range(2):
                split_rows["train"].append(
                    {
                        "parcel_id": f"{scenario}_tr_{class_index}_{group_index}",
                        "year": 2020,
                        protocol.TARGET_COL: crop_id,
                        **feature_values,
                    }
                )
                split_rows["val"].append(
                    {
                        "parcel_id": f"{scenario}_va_{class_index}_{group_index}",
                        "year": 2021,
                        protocol.TARGET_COL: crop_id,
                        **feature_values,
                    }
                )
            split_rows["test"].append(
                {
                    "parcel_id": f"{scenario}_te_{class_index}",
                    "year": 2024,
                    protocol.TARGET_COL: crop_id,
                    **feature_values,
                }
            )
        for split, rows in split_rows.items():
            pd.DataFrame(rows).to_csv(
                scenario_dir / f"{split}_fused_clean.csv.gz",
                index=False,
                compression="gzip",
            )
        reference_context = pd.DataFrame(split_rows["test"])[
            ["parcel_id", "year", protocol.TARGET_COL]
        ]
        context_dir = reference_root / scenario / "diagnostics"
        context_dir.mkdir(parents=True)
        reference_context.to_csv(
            context_dir / "e05_test_meta_context.csv.gz",
            index=False,
            compression="gzip",
        )

    monkeypatch.setenv("P1_MATERIALIZE", "0")
    notebook = read_notebook(notebook_path)
    namespace = {"display": lambda *args, **kwargs: None}
    previous = Path.cwd()
    try:
        os.chdir(experiment)
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                exec(compile(source, f"audit_cell_{index}", "exec"), namespace)
    finally:
        os.chdir(previous)

    preflight = project / "output/experiments/P1_parcel_disjoint_leakage_control/preflight"
    success = json.loads((preflight / "PREFLIGHT_SUCCESS.json").read_text())
    assert success["status"] == "PASS"
    assert success["materialized"] is False
    contracts = pd.read_csv(preflight / "preflight_contracts.csv")
    assert set(contracts["status"]) == {"PASS"}
    assert (contracts["test_key_sha256"] == contracts["reference_key_sha256"]).all()


def _imported_names(notebook) -> set[str]:
    names: set[str] = set()
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        for line in "".join(cell.get("source", [])).splitlines():
            match = re.match(r"\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", line)
            if match:
                names.add(match.group(1))
    return names


def _generated_source(path) -> str:
    """The executable text of a generated artefact, notebook or plain script."""
    if path.suffix == ".ipynb":
        notebook = read_notebook(path)
        return "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
    return path.read_text(encoding="utf-8")


# The clones are lifted out of two directories, and both hold modules that the
# originals import as plain neighbours.
NEIGHBOUR_DIRS = ("notebooks", "scripts")


@pytest.mark.parametrize(
    "key", ["e05_notebook", "e07_notebook", "e07_script", "analysis_notebook"]
)
def test_clones_can_import_their_sources_neighbours(tmp_path, key):
    """Every neighbour module a source imports must stay importable in the clone.

    The originals live in `notebooks/` and `scripts/` and import their
    neighbours there with nothing but the working directory or the caller's
    `sys.path` to find them. The clones live in the experiment directory, so
    each such import resolves only if the clone puts the original's directory
    back on `sys.path`.

    This has now cost two runs. `e05_e06_visual_refresh` is imported on the last
    line of the interpretability cell, so it failed three and a half hours into
    a scenario with every result already written; `e07_dynamic_ensembler` failed
    seven seconds into Gate D, after Gate C had spent twelve hours. Both are
    cheap to catch here and expensive to catch there.
    """
    builder = load_builder()
    outputs = builder.build_all(PROJECT_ROOT, destination=tmp_path)
    text = _generated_source(outputs[key])
    imported = set(
        re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", text, re.M)
    )

    checked = 0
    for directory in NEIGHBOUR_DIRS:
        neighbours = {p.stem for p in (PROJECT_ROOT / directory).glob("*.py")}
        needed = imported & neighbours
        if not needed:
            continue
        checked += 1
        assert "sys.path" in text and f'"{directory}"' in text, (
            f"{key} imports {sorted(needed)} from {directory}/, "
            f"but never puts {directory}/ on sys.path"
        )
        for name in sorted(needed):
            assert (PROJECT_ROOT / directory / f"{name}.py").is_file()

    if not checked:
        pytest.skip(f"{key} imports no neighbour of its source")
