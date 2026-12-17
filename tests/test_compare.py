"""Seam 3: `so-tagger compare`, the Candidate against the Production release, through the CLI.

Taggers trained on the fixture dataset stand in for the Production release; Taggers trained on a
grown variant of it, which adds Questions tagged `rust`, stand in for the Candidate.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from so_tagger.cli import app
from tests.conftest import FIXTURE_DATASET, needs_transformer_extra

runner = CliRunner()

RUST_TITLES = (
    "Rust borrow checker error when moving a value",
    "Rust lifetime annotation on a struct field",
    "Rust cargo build fails to find a crate",
    "Rust match on an enum with data",
    "Rust trait object versus generic parameter",
    "Rust Option unwrap panics on None",
    "Rust iterator collect into a HashMap",
    "Rust Result question mark operator",
    "Rust Box Rc and RefCell differences",
    "Rust async tokio runtime spawn",
)


@dataclass(frozen=True)
class TrainedRun:
    """What one training run leaves behind: prepared data, split and one directory per kind."""

    prepared: Path
    splits: Path
    taggers: Path


def invoke(*args: str | Path) -> Result:
    result = runner.invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, result.output
    return result


def grown_dataset(directory: Path) -> Path:
    """The fixture dataset plus ten Questions tagged `rust`, a new Supported tag."""
    raw = directory / "grown.csv"
    rows = "".join(f"{9000 + i},rust,99,0,{title}\n" for i, title in enumerate(RUST_TITLES))
    raw.write_text(FIXTURE_DATASET.read_text(encoding="utf-8") + rows, encoding="utf-8")
    return raw


def train_run(directory: Path, raw: Path, config: Path, kinds: tuple[str, ...]) -> TrainedRun:
    run = TrainedRun(directory / "prepared", directory / "splits", directory / "taggers")
    invoke("prepare", "--raw", raw, "--output-dir", run.prepared, "--config", config)
    invoke("split", "--prepared-dir", run.prepared, "--output-dir", run.splits, "--config", config)
    for kind in kinds:
        invoke(
            "train",
            "--tagger",
            kind,
            "--splits-dir",
            run.splits,
            "--output-dir",
            run.taggers / kind,
            "--config",
            config,
        )
    return run


def write_config(directory: Path, config_toml: str, tolerance: float | None = None) -> Path:
    if tolerance is not None:
        config_toml = config_toml.replace("tolerance = 0.01", f"tolerance = {tolerance}")
    path = directory / "config.toml"
    path.write_text(config_toml, encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def production(tmp_path_factory: pytest.TempPathFactory, fixture_config_toml: str) -> TrainedRun:
    """A Linear tagger trained on the fixture dataset."""
    directory = tmp_path_factory.mktemp("production")
    config = write_config(directory, fixture_config_toml)
    return train_run(directory, FIXTURE_DATASET, config, ("linear",))


@pytest.fixture(scope="module")
def grown(tmp_path_factory: pytest.TempPathFactory, fixture_config_toml: str) -> TrainedRun:
    """A Linear tagger trained on the grown dataset, which supports `rust` too."""
    directory = tmp_path_factory.mktemp("grown")
    config = write_config(directory, fixture_config_toml)
    return train_run(directory, grown_dataset(directory), config, ("linear",))


def compare(
    candidate: TrainedRun,
    production: Path,
    output_dir: Path,
    config: Path,
    *extra: str,
    splits: Path | None = None,
) -> Result:
    return runner.invoke(
        app,
        [
            str(arg)
            for arg in (
                "compare",
                "--candidate-dir",
                candidate.taggers,
                "--production-dir",
                production,
                "--prepared-dir",
                candidate.prepared,
                "--splits-dir",
                splits or candidate.splits,
                "--config",
                config,
                "--output",
                output_dir / "comparison.json",
                "--table",
                output_dir / "comparison.md",
                *extra,
            )
        ],
    )


def read_comparison(output_dir: Path) -> dict[str, Any]:
    comparison: dict[str, Any] = json.loads(
        (output_dir / "comparison.json").read_text(encoding="utf-8")
    )
    return comparison


def test_a_candidate_equal_to_the_production_release_passes(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml)

    result = compare(production, production.taggers, tmp_path, config, "--tagger", "linear")

    assert result.exit_code == 0, result.output
    comparison = read_comparison(tmp_path)
    assert comparison["passed"] is True
    linear = comparison["taggers"]["linear"]
    assert linear["candidate_micro_f1"] == linear["production_micro_f1"] > 0
    assert (linear["difference"], linear["tolerance"], linear["passed"]) == (0.0, 0.01, True)
    assert comparison["supported_tags"] == {"added": [], "removed": []}


def test_the_supported_tags_added_and_removed_are_listed(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun, grown: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml)

    added = compare(grown, production.taggers, tmp_path / "added", config, "--tagger", "linear")
    compare(production, grown.taggers, tmp_path / "removed", config, "--tagger", "linear")

    assert added.exit_code == 0, added.output
    assert read_comparison(tmp_path / "added")["supported_tags"] == {
        "added": ["rust"],
        "removed": [],
    }
    assert read_comparison(tmp_path / "removed")["supported_tags"] == {
        "added": [],
        "removed": ["rust"],
    }
    assert "**Supported tags added**: `rust`" in added.output
    assert "**Supported tags removed**: none" in added.output


def test_a_supported_tag_the_production_release_does_not_know_scores_nothing_for_it(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun, grown: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml)
    # A test split of `rust` Questions only: the Production release can never suggest their Tag.
    splits = tmp_path / "splits"
    splits.mkdir()
    rust_questions = [
        line
        for line in (grown.prepared / "questions.jsonl").read_text("utf-8").splitlines()
        if json.loads(line)["tags"] == ["rust"]
    ]
    (splits / "test.jsonl").write_text("\n".join(rust_questions) + "\n", encoding="utf-8")

    result = compare(
        grown, production.taggers, tmp_path, config, "--tagger", "linear", splits=splits
    )

    assert result.exit_code == 0, result.output
    comparison = read_comparison(tmp_path)
    assert comparison["n_test_questions"] == len(RUST_TITLES)
    linear = comparison["taggers"]["linear"]
    assert linear["production_micro_f1"] == 0.0
    assert linear["candidate_micro_f1"] > 0.0


# Regularised this hard, the Linear tagger barely learns: a Candidate clearly worse than the
# Production release trained on the same data with the fixture configuration.
WEAK_LINEAR = ("C = 10.0", "C = 0.0001")


def weak_linear_tagger(directory: Path, config_toml: str, run: TrainedRun) -> Path:
    directory.mkdir()
    config = write_config(directory, config_toml.replace(*WEAK_LINEAR))
    tagger_dir = directory / "linear"
    invoke(
        "train",
        "--splits-dir",
        run.splits,
        "--output-dir",
        tagger_dir,
        "--config",
        config,
    )
    return tagger_dir


def test_a_candidate_below_the_production_release_by_more_than_the_tolerance_fails(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml)
    candidate = TrainedRun(production.prepared, production.splits, tmp_path / "candidate")
    weak = weak_linear_tagger(tmp_path / "weak", fixture_config_toml, production)
    shutil.copytree(weak, candidate.taggers / "linear")

    result = compare(candidate, production.taggers, tmp_path, config, "--tagger", "linear")

    assert result.exit_code == 1
    comparison = read_comparison(tmp_path)
    linear = comparison["taggers"]["linear"]
    assert linear["difference"] < -0.01
    assert (linear["passed"], comparison["passed"]) == (False, False)
    assert "Error: The linear Tagger regresses" in result.output
    assert (
        (tmp_path / "comparison.md")
        .read_text(encoding="utf-8")
        .startswith("## Candidate (dev) against the Production release (dev): failed")
    )


def test_a_negative_tolerance_rejects_a_candidate_equal_to_the_production_release(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml, tolerance=-0.01)

    result = compare(production, production.taggers, tmp_path, config, "--tagger", "linear")

    assert result.exit_code == 1
    assert read_comparison(tmp_path)["taggers"]["linear"]["tolerance"] == -0.01


def test_one_regressing_tagger_kind_fails_the_whole_comparison(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun
) -> None:
    needs_transformer_extra("transformer")
    config = write_config(tmp_path, fixture_config_toml)
    transformer = tmp_path / "transformer"
    invoke(
        "train",
        "--tagger",
        "transformer",
        "--splits-dir",
        production.splits,
        "--output-dir",
        transformer,
        "--config",
        config,
    )
    # The same Transformer tagger on both sides; a weak Linear tagger in the Candidate only.
    production_dir = tmp_path / "production"
    shutil.copytree(production.taggers / "linear", production_dir / "linear")
    shutil.copytree(transformer, production_dir / "transformer")
    candidate = TrainedRun(production.prepared, production.splits, tmp_path / "candidate")
    weak = weak_linear_tagger(tmp_path / "weak", fixture_config_toml, production)
    shutil.copytree(weak, candidate.taggers / "linear")
    shutil.copytree(transformer, candidate.taggers / "transformer")

    result = compare(candidate, production_dir, tmp_path, config)

    assert result.exit_code == 1
    comparison = read_comparison(tmp_path)
    verdicts = {kind: tagger["passed"] for kind, tagger in comparison["taggers"].items()}
    assert verdicts == {"linear": False, "transformer": True}
    assert comparison["passed"] is False
    assert "The linear Tagger regresses" in result.output
    assert "The transformer Tagger regresses" not in result.output


def test_a_candidate_not_trained_on_the_prepared_data_is_refused(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun, grown: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml)
    # The Taggers trained on the fixture dataset, paired with the grown dataset's prepared data.
    mismatched = TrainedRun(grown.prepared, grown.splits, production.taggers)

    result = compare(mismatched, production.taggers, tmp_path, config, "--tagger", "linear")

    assert result.exit_code == 1
    assert "was not trained on the prepared data" in result.output
    assert not (tmp_path / "comparison.json").exists()


def test_an_unknown_tagger_kind_is_rejected(
    tmp_path: Path, fixture_config_toml: str, production: TrainedRun
) -> None:
    config = write_config(tmp_path, fixture_config_toml)

    result = compare(production, production.taggers, tmp_path, config, "--tagger", "forest")

    assert result.exit_code == 2
    assert "Unknown Tagger kind 'forest'" in result.output
