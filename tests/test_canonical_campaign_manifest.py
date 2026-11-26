from scripts.canonical_campaign_manifest import (
    CANONICAL_STEPS,
    E16_FRACTIONS,
    E16_SEEDS,
    EXPECTED_CLASS_IDS,
    expected_experiment_names,
)


def test_retained_scope_excludes_e15():
    keys = [step.key for step in CANONICAL_STEPS]
    assert keys == [f"E{i:02d}" for i in range(1, 15)] + ["E16"]
    assert "E15" not in keys


def test_e16_uses_five_seeds_and_seven_fractions():
    assert E16_SEEDS == (42, 43, 44, 45, 46)
    assert E16_FRACTIONS == (0.001, 0.003, 0.01, 0.03, 0.10, 0.30, 1.0)


def test_experiment_names_are_unique():
    names = expected_experiment_names()
    assert len(names) == len(set(names))


def test_dependencies_reference_earlier_steps():
    seen = set()
    for step in CANONICAL_STEPS:
        assert set(step.dependencies) <= seen
        seen.add(step.key)


def test_all_steps_target_clean_taxonomy_outputs():
    for step in CANONICAL_STEPS:
        assert "clean_taxonomy" in step.experiment_name


def test_expected_clean_taxonomy_matches_executed_class_mapping():
    assert EXPECTED_CLASS_IDS == (110, 120, 150, 160, 170, 330, 435, 438, 510, 770)
