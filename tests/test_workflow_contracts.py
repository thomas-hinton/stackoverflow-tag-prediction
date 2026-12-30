"""Seam 10 style: the CT, pipeline and deployment workflows, read as GitHub reads them.

A workflow run cannot be started from the tests: they check the contracts between the manual CT
entry point, its two reusable building blocks (train and publish) and the CD workflow, so that a
change on either side of a `workflow_call` cannot silently break a training run or a Release.
They check that the pipeline trains through the same train block and never overlaps a CT run,
that its dry run writes nothing to the repository and that its real run stops at the verdict.
They also check the Render deployment's inputs, and its secrets against those the operations
guide tells the maintainer to create.
"""

import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from so_tagger.release import release_notes
from tests.conftest import FIXTURE_DATASET
from tests.test_release import a_report

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
OPERATIONS = ROOT / "docs" / "operations.md"

CT = "ct.yml"
TRAIN = "ct-train.yml"
PUBLISH = "ct-publish.yml"
CD = "cd.yml"
PIPELINE = "pipeline.yml"

Workflow = dict[str, Any]


def load(name: str) -> Workflow:
    raw: dict[Any, Any] = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    # YAML 1.1 reads the bare key `on` as the boolean true.
    return {("on" if key is True else key): value for key, value in raw.items()}


def calls(workflow: Workflow) -> dict[str, dict[str, Any]]:
    """The jobs of a workflow that call a local reusable workflow, by called file name."""
    return {
        Path(job["uses"]).name: job
        for job in workflow["jobs"].values()
        if job.get("uses", "").startswith("./.github/workflows/")
    }


def job_calling(workflow: Workflow, called: str) -> tuple[str, dict[str, Any]]:
    for job_id, job in workflow["jobs"].items():
        if Path(job.get("uses", "")).name == called:
            return job_id, job
    raise AssertionError(f"No job calls {called}")


def test_the_manual_ct_inputs_and_their_defaults_are_unchanged() -> None:
    triggers = load(CT)["on"]

    assert set(triggers) == {"workflow_dispatch"}
    inputs = {
        name: {key: value for key, value in spec.items() if key != "description"}
        for name, spec in triggers["workflow_dispatch"]["inputs"].items()
    }
    assert inputs == {
        "version": {"required": True, "type": "string"},
        "dry_run": {"required": False, "type": "boolean", "default": False},
        "taggers": {
            "required": False,
            "type": "choice",
            "options": ["both", "linear", "transformer"],
            "default": "both",
        },
    }


def test_the_train_block_is_callable_with_a_release_tag_the_taggers_and_a_ref() -> None:
    call = load(TRAIN)["on"]["workflow_call"]

    assert set(load(TRAIN)["on"]) == {"workflow_call"}
    assert call["inputs"]["release_tag"]["required"] is True
    assert call["inputs"]["taggers"]["default"] == "both"
    assert call["inputs"]["ref"]["required"] is False
    assert set(call["outputs"]) >= {
        "run_id",
        "commit",
        "prepared",
        "linear_gate",
        "transformer_gate",
    }


def test_the_publish_block_is_callable_with_a_run_id_a_release_tag_and_a_target_commit() -> None:
    call = load(PUBLISH)["on"]["workflow_call"]

    assert set(load(PUBLISH)["on"]) == {"workflow_call", "workflow_dispatch"}
    assert {name for name, spec in call["inputs"].items() if spec["required"]} == {
        "run_id",
        "release_tag",
        "target",
    }
    assert "released" in call["outputs"]


def test_the_publish_block_takes_what_the_pipeline_release_notes_add_as_optional_inputs() -> None:
    inputs = load(PUBLISH)["on"]["workflow_call"]["inputs"]

    for name in ("comparison_artifact", "data_stats_artifact", "pull_request_url", "demo_url"):
        assert inputs[name] == {
            "description": inputs[name]["description"],
            "required": False,
            "type": "string",
            "default": "",
        }


def test_the_publish_block_renders_the_release_notes_from_the_template() -> None:
    steps = load(PUBLISH)["jobs"]["publish"]["steps"]
    runs = [step.get("run", "") for step in steps]
    render = next(index for index, run in enumerate(runs) if "so-tagger release-notes" in run)
    create = next(index for index, run in enumerate(runs) if "gh release create" in run)

    assert render < create
    assert "> release-notes.md" in runs[render]
    for option in ("--release-tag", "--repository", "--run-url", "--comparison", "--data-stats"):
        assert option in runs[render]
    assert "--notes-file release-notes.md" in runs[create]
    # The train run's notes are not reused: the publish block renders its own.
    assert "release-notes.md" not in "".join(runs[:render])


def test_the_publish_block_can_be_launched_by_hand_with_the_inputs_of_its_call() -> None:
    # To republish a Release from the train run's artifacts after a failure past the merge.
    triggers = load(PUBLISH)["on"]

    assert triggers["workflow_dispatch"]["inputs"] == triggers["workflow_call"]["inputs"]


def test_the_publish_block_passes_the_data_statistics_only_when_their_artifact_is_given() -> None:
    steps = load(PUBLISH)["jobs"]["publish"]["steps"]
    (download,) = [
        step
        for step in steps_using(PUBLISH, "publish", "actions/download-artifact")
        if step["with"].get("name") == "${{ inputs.data_stats_artifact }}"
    ]
    render = step_script(PUBLISH, "publish", "Write the Release notes")
    write = next(step for step in steps if step.get("name") == "Write the Release notes")

    assert download["if"] == "${{ inputs.data_stats_artifact != '' }}"
    assert download["with"]["run-id"] == "${{ inputs.run_id }}"
    assert write["env"]["DATA_STATS_ARTIFACT"] == "${{ inputs.data_stats_artifact }}"
    assert (
        'if [ -n "$DATA_STATS_ARTIFACT" ]; then '
        "options+=(--data-stats data-stats/data-stats.json); fi"
    ) in render


def test_ct_calls_the_publish_block_with_its_required_inputs_only() -> None:
    _, publish = job_calling(load(CT), PUBLISH)

    assert set(publish["with"]) == {"run_id", "release_tag", "target"}


@pytest.mark.parametrize("block", [TRAIN, PUBLISH])
def test_each_block_output_reads_a_job_of_that_block(block: str) -> None:
    workflow = load(block)

    for name, output in workflow["on"]["workflow_call"]["outputs"].items():
        job_id = output["value"].split("jobs.", 1)[1].split(".", 1)[0]
        assert job_id in workflow["jobs"], f"{block} output {name} reads an unknown job"


def test_the_train_block_never_creates_a_tag_or_a_release() -> None:
    text = (WORKFLOWS / TRAIN).read_text(encoding="utf-8")

    assert load(TRAIN)["permissions"] == {"contents": "read"}
    for command in ("gh release create", "git tag", "git push"):
        assert command not in text


def test_the_publish_block_releases_with_the_default_token_so_no_release_event_fires() -> None:
    workflow = load(PUBLISH)
    text = (WORKFLOWS / PUBLISH).read_text(encoding="utf-8")

    assert "secrets." not in text
    assert all(job["env"]["GH_TOKEN"] == "${{ github.token }}" for job in workflow["jobs"].values())
    assert "gh release create" in text


def test_ct_holds_the_ct_concurrency_group_without_cancellation() -> None:
    assert load(CT)["concurrency"] == {"group": "ct", "cancel-in-progress": False}


@pytest.mark.parametrize("block", [TRAIN, PUBLISH])
def test_the_blocks_run_in_their_callers_ct_concurrency_group(block: str) -> None:
    # A called workflow declaring its caller's group deadlocks: GitHub cancels the run. The
    # blocks declare none, and every workflow calling them holds `ct` without cancellation.
    workflow = load(block)
    assert "concurrency" not in workflow
    assert all("concurrency" not in job for job in workflow["jobs"].values())

    callers = [path.name for path in WORKFLOWS.glob("*.yml") if block in calls(load(path.name))]
    assert callers
    for caller in callers:
        assert load(caller)["concurrency"] == {"group": "ct", "cancel-in-progress": False}


@pytest.mark.parametrize("called", [TRAIN, PUBLISH, CD])
def test_every_call_from_ct_passes_the_inputs_the_called_workflow_declares(called: str) -> None:
    _, job = job_calling(load(CT), called)
    declared = load(called)["on"]["workflow_call"]["inputs"]
    given = set(job.get("with", {}))

    assert given <= set(declared)
    assert {name for name, spec in declared.items() if spec.get("required")} <= given


def test_ct_publishes_the_run_it_trained_on_its_own_commit() -> None:
    ct = load(CT)
    train_id, _ = job_calling(ct, TRAIN)
    _, publish = job_calling(ct, PUBLISH)

    assert train_id in publish["needs"]
    assert publish["with"]["run_id"] == f"${{{{ needs.{train_id}.outputs.run_id }}}}"
    assert publish["with"]["target"] == f"${{{{ needs.{train_id}.outputs.commit }}}}"
    assert "dry_run" in publish["if"]


def test_ct_calls_cd_with_the_release_tag_after_a_release() -> None:
    ct = load(CT)
    publish_id, _ = job_calling(ct, PUBLISH)
    _, deliver = job_calling(ct, CD)

    _, publish = job_calling(ct, PUBLISH)

    assert publish_id in deliver["needs"]
    assert f"needs.{publish_id}.outputs.released == 'true'" in deliver["if"]
    assert deliver["with"]["release_tag"] == publish["with"]["release_tag"]


def test_publish_is_granted_what_it_declares() -> None:
    # A called workflow can only narrow the permissions of the job calling it.
    _, job = job_calling(load(CT), PUBLISH)

    assert job["permissions"] == load(PUBLISH)["permissions"]


def test_the_release_notes_name_the_images_cd_pushes() -> None:
    # The notes derive the image names from the repository and the Release tag, as CD does.
    pushed = [
        step["with"]["tags"]
        for job in load(CD)["jobs"].values()
        for step in job["steps"]
        if step.get("with", {}).get("push") is True
    ]
    images = re.findall(r'echo "image=(\S+)"', (WORKFLOWS / CD).read_text(encoding="utf-8"))
    notes = release_notes([a_report("linear", 0.5)], release_tag="v1.4.0", repository="O/R")
    tag = "${{ steps.release.outputs.tag }}"

    assert images == ["ghcr.io/${REPOSITORY,,}"] * 2 + ["ghcr.io/${REPOSITORY,,}-demo"]
    assert sum(f":{tag}\n" in tags for tags in pushed) == 2  # the full API and the demo
    assert sum(f":{tag}-linear\n" in tags for tags in pushed) == 1
    for name in ("o/r:v1.4.0", "o/r:v1.4.0-linear", "o/r-demo:v1.4.0"):
        assert f"`ghcr.io/{name}`" in notes


DEPLOY = "deploy-render.yml"


def test_the_render_deployment_takes_a_release_tag_when_called_or_launched_by_hand() -> None:
    triggers = load(DEPLOY)["on"]

    assert set(triggers) == {"workflow_call", "workflow_dispatch"}
    for trigger in ("workflow_call", "workflow_dispatch"):
        inputs = {
            name: {key: value for key, value in spec.items() if key != "description"}
            for name, spec in triggers[trigger]["inputs"].items()
        }
        assert inputs == {"release_tag": {"required": True, "type": "string"}}


def section(markdown: str, heading: str) -> str:
    """The text of a `## heading` section, up to the next section of the same level."""
    return markdown.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_the_render_deployment_reads_the_deploy_hook_secrets_documented_for_render() -> None:
    workflow = load(DEPLOY)
    text = (WORKFLOWS / DEPLOY).read_text(encoding="utf-8")
    render = section(OPERATIONS.read_text(encoding="utf-8"), "Deploying on Render")
    hooks = {"RENDER_API_DEPLOY_HOOK", "RENDER_DEMO_DEPLOY_HOOK"}

    assert set(re.findall(r"secrets\.(\w+)", text)) == hooks
    assert set(workflow["on"]["workflow_call"]["secrets"]) == hooks
    for secret in hooks:
        assert f"`{secret}`" in render, f"{secret} is not documented in the Render section"
        assert f"gh secret set {secret}" in render
    assert "Manual Deploy" not in render


REPRODUCIBILITY_STEP = "Check that the split is reproducible"
SO_TAGGER = Path(sys.executable).parent / "so-tagger"


def step_script(workflow: str, job: str, name: str) -> str:
    steps = load(workflow)["jobs"][job]["steps"]
    return str(next(step["run"] for step in steps if step.get("name") == name))


def run(
    *command: str, cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, check=False)


def git(repo: Path, *args: str) -> None:
    result = run("git", *args, cwd=repo)
    assert result.returncode == 0, result.stderr


def so_tagger(repo: Path, *args: str) -> None:
    result = run(str(SO_TAGGER), *args, cwd=repo)
    assert result.returncode == 0, result.stdout + result.stderr


def fake_uv(directory: Path) -> None:
    """A `uv` whose `uv run so-tagger ...` runs the real CLI of this checkout."""
    uv = directory / "uv"
    uv.write_text(
        f'#!/bin/sh\n[ "$1" = run ] && [ "$2" = so-tagger ] || exit 2\nshift 2\n'
        f'exec {SO_TAGGER} "$@"\n',
        encoding="utf-8",
    )
    uv.chmod(0o755)


class ReleasedRepository:
    """A git repository shaped like this one, on the fixture dataset, whose Production release
    `v1.0.0` was tagged before the Questions with an id of 1400 or more were collected."""

    def __init__(self, root: Path, config_text: str) -> None:
        self.repo = root / "repo"
        self.bin = root / "bin"
        self.repo.mkdir()
        (self.repo / "data").mkdir()
        (self.repo / "config.toml").write_text(config_text, encoding="utf-8")
        rows = FIXTURE_DATASET.read_text(encoding="utf-8").splitlines(keepends=True)
        early = [rows[0], *(row for row in rows[1:] if int(row.split(",", 1)[0]) < 1400)]
        self.raw = self.repo / "data" / "stackoverflow_posts.csv"
        self.raw.write_text("".join(early), encoding="utf-8")
        git(self.repo, "init", "--quiet", "--initial-branch=main")
        git(self.repo, "remote", "add", "origin", str(self.repo))
        self._fake_tools()

    def _fake_tools(self) -> None:
        self.bin.mkdir()
        fake_uv(self.bin)
        gh = self.bin / "gh"  # lists the Releases
        gh.write_text('#!/bin/sh\nprintf "%s" "$FAKE_LATEST_RELEASE"\n', encoding="utf-8")
        gh.chmod(0o755)

    def commit(self, message: str) -> None:
        git(self.repo, "add", "--all")
        git(self.repo, "-c", "user.name=t", "-c", "user.email=t@example.com",
            "commit", "--quiet", "--message", message)  # fmt: skip

    def release(self) -> None:
        so_tagger(self.repo, "prepare")
        so_tagger(self.repo, "split")
        self.commit("v1.0.0")
        git(self.repo, "tag", "v1.0.0")

    def collect_and_extend(self, *, commit: bool = True) -> None:
        """Grow the raw dataset to the whole fixture and extend the split, committed or not."""
        self.raw.write_text(FIXTURE_DATASET.read_text(encoding="utf-8"), encoding="utf-8")
        previous = self.repo.parent / "previous"
        previous.mkdir()
        archive = subprocess.run(
            ["git", "archive", "v1.0.0", "data/splits"],
            cwd=self.repo,
            capture_output=True,
            check=True,
        )
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(previous, filter="data")
        so_tagger(self.repo, "prepare")
        so_tagger(self.repo, "split", "--previous-split", str(previous / "data" / "splits"))
        if commit:
            self.commit("Collect Questions")

    def check(self, latest_release: str) -> subprocess.CompletedProcess[str]:
        """Run the reproducibility step of the train block as GitHub runs it."""
        env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "FAKE_LATEST_RELEASE": latest_release,
            "RUNNER_TEMP": str(self.repo.parent / "runner-temp"),
        }
        (self.repo.parent / "runner-temp").mkdir(exist_ok=True)
        script = step_script(TRAIN, "prepare", REPRODUCIBILITY_STEP)
        return run("bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script,
                   cwd=self.repo, env=env)  # fmt: skip


@pytest.fixture
def released(tmp_path: Path, fixture_config_toml: str) -> ReleasedRepository:
    repository = ReleasedRepository(tmp_path, fixture_config_toml)
    repository.release()
    return repository


def test_the_split_check_accepts_a_split_extending_the_production_releases_split(
    released: ReleasedRepository,
) -> None:
    released.collect_and_extend()

    result = released.check(latest_release="v1.0.0")

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Previous split extended: 57 kept, 15 new" in result.stdout


def test_the_split_check_rejects_a_split_edited_by_hand_and_says_how_to_regenerate_it(
    released: ReleasedRepository,
) -> None:
    released.collect_and_extend()
    splits = released.repo / "data" / "splits"
    test_lines = (splits / "test.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (splits / "test.jsonl").write_text("".join(test_lines[1:]), encoding="utf-8")
    with (splits / "train.jsonl").open("a", encoding="utf-8") as train:
        train.write(test_lines[0])
    released.commit("Move a test Question to train")

    result = released.check(latest_release="v1.0.0")

    assert result.returncode == 1
    assert "::error::" in result.stdout
    assert "git archive v1.0.0 data/splits" in result.stdout
    assert "so-tagger split --previous-split" in result.stdout


def test_the_split_check_redraws_the_whole_split_when_there_is_no_release(
    released: ReleasedRepository,
) -> None:
    # Before any Release, the committed split is a full split.
    assert released.check(latest_release="").returncode == 0

    released.collect_and_extend()
    result = released.check(latest_release="")

    assert result.returncode == 1
    assert "uv run so-tagger prepare && uv run so-tagger split\n" in result.stdout


def test_the_split_check_accepts_the_uncommitted_data_a_caller_hands_over(
    released: ReleasedRepository,
) -> None:
    # As after the download of `data_artifact`: the grown data is in data/, not in a commit.
    released.collect_and_extend(commit=False)

    result = released.check(latest_release="v1.0.0")

    assert result.returncode == 0, result.stdout + result.stderr


def test_the_split_check_rejects_uncommitted_data_whose_split_was_not_extended(
    released: ReleasedRepository,
) -> None:
    released.collect_and_extend(commit=False)
    git(released.repo, "checkout", "--", "data/splits")

    result = released.check(latest_release="v1.0.0")

    assert result.returncode == 1
    assert "::error::" in result.stdout


def test_the_split_check_rejects_data_without_a_split_and_says_how_to_generate_it(
    released: ReleasedRepository,
) -> None:
    # As on a ref, or with handed-over data, that has no data/splits/.
    git(released.repo, "rm", "--quiet", "-r", "data/splits")
    released.commit("Remove the split")

    result = released.check(latest_release="v1.0.0")

    assert result.returncode == 1
    assert "::error::There is no split in data/splits/" in result.stdout
    assert '"Regenerating the split"' in result.stdout
    assert "git archive v1.0.0 data/splits" in result.stdout
    assert "so-tagger split --previous-split" in result.stdout


def test_the_train_block_reads_the_callers_data_in_every_job_that_uses_it() -> None:
    data_input = load(TRAIN)["on"]["workflow_call"]["inputs"]["data_artifact"]
    assert data_input["required"] is False
    assert data_input["default"] == ""

    for job, reader in (("prepare", "so-tagger prepare"), ("train", "so-tagger train")):
        steps = load(TRAIN)["jobs"][job]["steps"]
        (download,) = downloads(TRAIN, job)
        checkout = next(step for step in steps if "actions/checkout" in step.get("uses", ""))
        read = next(step for step in steps if reader in step.get("run", ""))

        assert download["if"] == "${{ inputs.data_artifact != '' }}"
        assert download["with"] == {"name": "${{ inputs.data_artifact }}", "path": "data"}
        assert steps.index(checkout) < steps.index(download) < steps.index(read)


VERDICTS_STEP = "Read the gate verdicts"


def read_verdicts(
    tmp_path: Path, requested: list[str], verdicts: dict[str, str]
) -> tuple[subprocess.CompletedProcess[str], dict[str, str]]:
    """Run the train block's verdict-reading step as GitHub runs it, after the download of the
    verdict artifacts: `requested` lists the Taggers the run trains (none when prepare failed),
    `verdicts` maps a Tagger to the content of its verdict file. A Tagger left out of
    `verdicts` has no verdict artifact."""
    (tmp_path / "gate").mkdir()
    for kind, verdict in verdicts.items():
        (tmp_path / "gate" / f"{kind}.verdict").write_text(f"{verdict}\n", encoding="utf-8")
    output = tmp_path / "github-output"
    output.touch()
    env = {
        **os.environ,
        # The prepare job's `taggers` output, a JSON list; empty when prepare failed.
        "TAGGERS": json.dumps(requested, separators=(",", ":")) if requested else "",
        "RELEASE_TAG": "v1.4.0",
        "GITHUB_OUTPUT": str(output),
    }
    script = step_script(TRAIN, "results", VERDICTS_STEP)
    result = run("bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script,
                 cwd=tmp_path, env=env)  # fmt: skip
    lines = output.read_text(encoding="utf-8").splitlines()
    return result, dict(line.split("=", 1) for line in lines)


def test_the_verdicts_of_two_taggers_that_reached_the_gate_are_read(tmp_path: Path) -> None:
    result, outputs = read_verdicts(
        tmp_path, ["linear", "transformer"], {"linear": "passed", "transformer": "failed"}
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert outputs == {"linear": "passed", "transformer": "failed"}


def test_a_tagger_the_run_did_not_request_is_not_run(tmp_path: Path) -> None:
    result, outputs = read_verdicts(tmp_path, ["linear"], {"linear": "passed"})

    assert result.returncode == 0, result.stdout + result.stderr
    assert outputs == {"linear": "passed", "transformer": "not-run"}


def test_a_tagger_stopped_before_the_gate_is_not_run(tmp_path: Path) -> None:
    # Its verdict file still holds the `not-run` written when its job started.
    result, outputs = read_verdicts(tmp_path, ["linear"], {"linear": "not-run"})

    assert result.returncode == 0, result.stdout + result.stderr
    assert outputs == {"linear": "not-run", "transformer": "not-run"}


def test_a_missing_verdict_artifact_fails_the_job_naming_the_tagger(tmp_path: Path) -> None:
    result, outputs = read_verdicts(tmp_path, ["linear", "transformer"], {"linear": "passed"})

    assert result.returncode == 1
    assert "::error::" in result.stdout
    assert "transformer-verdict-v1.4.0" in result.stdout
    assert outputs == {"linear": "passed"}


def test_no_tagger_is_requested_when_the_prepare_job_failed(tmp_path: Path) -> None:
    result, outputs = read_verdicts(tmp_path, [], {})

    assert result.returncode == 0, result.stdout + result.stderr
    assert outputs == {"linear": "not-run", "transformer": "not-run"}


RELEASE_TAG = "${{ inputs.release_tag }}"


def steps_using(workflow: str, job: str, action: str) -> list[dict[str, Any]]:
    return [
        step
        for step in load(workflow)["jobs"][job]["steps"]
        if str(step.get("uses", "")).startswith(f"{action}@")
    ]


def downloads(workflow: str, job: str) -> list[dict[str, Any]]:
    return steps_using(workflow, job, "actions/download-artifact")


def test_each_training_job_uploads_its_tagger_and_its_verdict_even_when_it_fails() -> None:
    uploads = {
        step["with"]["name"]: step
        for step in steps_using(TRAIN, "train", "actions/upload-artifact")
    }

    assert set(uploads) == {
        f"${{{{ matrix.tagger }}}}-tagger-{RELEASE_TAG}",
        f"${{{{ matrix.tagger }}}}-verdict-{RELEASE_TAG}",
    }
    for upload in uploads.values():
        assert upload["if"] == "${{ always() }}"
    verdict = uploads[f"${{{{ matrix.tagger }}}}-verdict-{RELEASE_TAG}"]["with"]["path"]
    assert "dist/" not in verdict
    assert "${{ env.METRICS }}" in verdict and "gate/" in verdict


@pytest.mark.parametrize(
    ("workflow", "job", "release_tag"),
    [
        (TRAIN, "results", RELEASE_TAG),
        (CT, "summary", "${{ needs.inputs.outputs.release_tag }}"),
    ],
)
def test_the_verdicts_and_the_summary_download_only_the_verdict_artifacts_with_a_short_timeout(
    workflow: str, job: str, release_tag: str
) -> None:
    (download,) = downloads(workflow, job)

    assert download["with"]["pattern"] == f"*-verdict-{release_tag}"
    assert download["continue-on-error"] is True
    assert download["timeout-minutes"] <= 5
    assert load(workflow)["jobs"][job]["timeout-minutes"] > download["timeout-minutes"]


def test_the_publish_block_downloads_only_the_tagger_artifacts() -> None:
    steps = downloads(PUBLISH, "publish")

    assert any(step["with"].get("pattern") == f"*-tagger-{RELEASE_TAG}" for step in steps)
    for step in steps:
        # Any other download names one artifact (the comparison), never a broader pattern.
        assert step["with"].get("pattern") == f"*-tagger-{RELEASE_TAG}" or (
            "pattern" not in step["with"] and step["with"].get("name")
        )


def test_the_pipeline_is_launched_by_hand_with_a_number_of_questions_as_a_dry_run() -> None:
    triggers = load(PIPELINE)["on"]

    assert set(triggers) == {"workflow_dispatch"}
    inputs = {
        name: {key: value for key, value in spec.items() if key != "description"}
        for name, spec in triggers["workflow_dispatch"]["inputs"].items()
    }
    # An empty n_questions means `default_questions` of config.toml, its only definition.
    assert inputs == {
        "n_questions": {"required": False, "type": "string", "default": ""},
        "dry_run": {"required": False, "type": "boolean", "default": True},
    }


def test_the_pipeline_never_overlaps_a_ct_run() -> None:
    pipeline = load(PIPELINE)

    assert pipeline["concurrency"] == {"group": "ct", "cancel-in-progress": False}
    assert all("concurrency" not in job for job in pipeline["jobs"].values())


def run_script(script: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run a step's script with the shell GitHub uses by default."""
    return run("bash", "-e", "-c", script, cwd=cwd, env={**os.environ, **env})


def test_the_pipeline_checks_the_caps_and_the_version_before_collecting() -> None:
    runs = [step.get("run", "") for step in load(PIPELINE)["jobs"]["collect"]["steps"]]
    order = [
        next(index for index, script in enumerate(runs) if command in script)
        for command in (
            "so-tagger collect --check-only",
            "so-tagger next-version",
            'so-tagger collect "${count[@]}"',
            "so-tagger split --previous-split",
        )
    ]

    assert order == sorted(set(order))


def test_the_pipeline_uploads_the_data_statistics_of_its_collection_as_their_own_artifact() -> None:
    pipeline = load(PIPELINE)
    collection = step_script(PIPELINE, "collect", "Collect Questions")
    uploads = {
        step["with"]["name"]: step
        for step in steps_using(PIPELINE, "collect", "actions/upload-artifact")
    }
    stats = uploads["pipeline-data-stats-${{ steps.version.outputs.release_tag }}"]

    # The name the real run will hand the publish block as its data_stats_artifact.
    assert '--data-stats "$DATA_STATS"' in collection
    assert stats["with"]["path"] == "${{ env.DATA_STATS }}"
    assert stats["with"]["if-no-files-found"] == "error"
    assert pipeline["jobs"]["collect"]["env"]["DATA_STATS"] == "metrics/data-stats.json"
    for count in ("raw_questions_before", "raw_questions_after"):
        assert f'echo "{count}=' in collection
        assert pipeline["jobs"]["collect"]["outputs"][count] == (
            f"${{{{ steps.collection.outputs.{count} }}}}"
        )


def test_the_pipeline_summary_reads_the_raw_questions_from_the_collect_job() -> None:
    write = next(
        step
        for step in load(PIPELINE)["jobs"]["summary"]["steps"]
        if step.get("name") == "Write the summary"
    )

    assert (
        write["env"]["RAW_QUESTIONS_BEFORE"] == "${{ needs.collect.outputs.raw_questions_before }}"
    )
    assert write["env"]["RAW_QUESTIONS_AFTER"] == "${{ needs.collect.outputs.raw_questions_after }}"


def test_each_pipeline_job_downloads_only_what_it_reads() -> None:
    tag = "${{ needs.collect.outputs.release_tag }}"

    def wanted(job: str) -> set[str]:
        return {
            step["with"].get("pattern") or step["with"]["name"] for step in downloads(PIPELINE, job)
        }

    assert wanted("compare") == {f"pipeline-data-{tag}", f"*-tagger-{tag}"}
    assert wanted("docs") == {f"*-verdict-{tag}"}
    # Whatever happened before, the outcome is classified and the summary is written.
    for job in ("verdict", "summary"):
        assert wanted(job) == {f"*-verdict-{tag}", f"pipeline-comparison-{tag}"}
        assert load(PIPELINE)["jobs"][job]["if"] == "${{ always() }}"
        for step in downloads(PIPELINE, job):
            assert step["continue-on-error"] is True


def test_the_pipeline_docs_quote_the_size_of_the_grown_raw_dataset() -> None:
    pipeline = load(PIPELINE)
    collection = step_script(PIPELINE, "collect", "Collect Questions")
    regenerate = step_script(PIPELINE, "docs", "Regenerate the documentation blocks")

    # Counted once the Questions are appended, and handed over as a job output, not an artifact.
    assert collection.index("so-tagger collect") < collection.index("so-tagger raw-questions")
    assert 'echo "raw_questions=$raw_questions" >> "$GITHUB_OUTPUT"' in collection
    assert (
        pipeline["jobs"]["collect"]["outputs"]["raw_questions"]
        == "${{ steps.collection.outputs.raw_questions }}"
    )
    assert pipeline["jobs"]["docs"]["env"]["RAW_QUESTIONS"] == (
        "${{ needs.collect.outputs.raw_questions }}"
    )
    assert '--raw-questions "$RAW_QUESTIONS"' in regenerate


def write_metrics_files(directory: Path) -> None:
    """The Metrics files of the verdict artifacts, as the summary job downloads them."""
    (directory / "metrics").mkdir(parents=True)
    for kind, micro_f1 in (("linear", 0.50847), ("transformer", 0.49)):
        report = {"schema_version": 1, "tagger": kind, "metrics": {"micro_f1": micro_f1}}
        (directory / "metrics" / f"{kind}-test.json").write_text(json.dumps(report))


def write_comparison_artifact(directory: Path, *, passed: bool) -> None:
    """The comparison artifact, whose Linear tagger regresses unless ``passed``."""
    scores = {"candidate_micro_f1": 0.5, "production_micro_f1": 0.5, "tolerance": 0.01}
    report = {
        "schema_version": 1,
        "passed": passed,
        "taggers": {
            "linear": {**scores, "candidate_micro_f1": 0.5 if passed else 0.4, "passed": passed},
            "transformer": {**scores, "passed": True},
        },
    }
    (directory / "comparison").mkdir(parents=True)
    (directory / "comparison" / "comparison.json").write_text(json.dumps(report))
    (directory / "comparison" / "comparison.md").write_text("## The table of the comparison\n")


def write_pipeline_summary(tmp_path: Path, *, classify: bool = True, **env: str) -> str:
    """The summary written after the verdict job; without ``classify``, as if that job had died."""
    summary = tmp_path / "summary.md"
    summary.touch()
    values = {
        "RELEASE_TAG": "v1.5.0",
        "PRODUCTION": "v1.4.0",
        "COLLECTION": "Asked for 200 Questions: 190 collected, 180 appended, 10 already.",
        "RAW_QUESTIONS_BEFORE": "4200",
        "RAW_QUESTIONS_AFTER": "4380",
        "LINEAR_GATE": "passed",
        "TRANSFORMER_GATE": "failed",
        "DRY_RUN": "true",
        "BRANCH": "main",
        "PULL_REQUEST": "",
        "CI_CONCLUSION": "",
        **env,
    }
    outputs = classify_outcome(tmp_path, **values) if classify else {}
    result = run_script(
        step_script(PIPELINE, "summary", "Write the summary"),
        tmp_path,
        **values,
        OUTCOME=outputs.get("outcome", ""),
        GATES=outputs.get("gates", ""),
        GITHUB_STEP_SUMMARY=str(summary),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return summary.read_text(encoding="utf-8")


def classify_outcome(tmp_path: Path, **env: str) -> dict[str, str]:
    """The outputs of the verdict job's classification, on the artifacts in ``tmp_path``."""
    tools = tmp_path / "bin"
    tools.mkdir()
    fake_uv(tools)
    path = f"{tools}{os.pathsep}{os.environ['PATH']}"
    output = tmp_path / "outcome-output"
    output.touch()
    result = run_script(
        step_script(PIPELINE, "verdict", "Classify the outcome"),
        tmp_path,
        **{**env, "PATH": path, "GITHUB_OUTPUT": str(output)},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return step_outputs(output)


def step_outputs(path: Path) -> dict[str, str]:
    """What a step wrote to GITHUB_OUTPUT, multi-line values included."""
    outputs: dict[str, str] = {}
    lines = iter(path.read_text(encoding="utf-8").splitlines())
    for line in lines:
        if "<<" in line:
            name, delimiter = line.split("<<", 1)
            outputs[name] = "\n".join(iter(lines.__next__, delimiter))
        else:
            name, outputs[name] = line.split("=", 1)
    return outputs


def test_the_pipeline_summary_shows_the_version_the_counts_and_every_verdict(
    tmp_path: Path,
) -> None:
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "linear.txt").write_text("Quality gate passed: linear.\n")
    (tmp_path / "gate" / "transformer.txt").write_text("Error: Quality gate failed: 0.1.\n")
    (tmp_path / "comparison").mkdir()
    table = "## Candidate (v1.5.0) against the Production release (v1.4.0): failed\n"
    (tmp_path / "comparison" / "comparison.md").write_text(table)

    summary = write_pipeline_summary(tmp_path)

    assert "Candidate v1.5.0" in summary
    assert "Production release v1.4.0" in summary
    assert "Asked for 200 Questions: 190 collected, 180 appended" in summary
    assert "Raw dataset: 4200 Questions before the collection, 4380 after." in summary
    assert "| linear | passed | Quality gate passed: linear. |" in summary
    assert "| transformer | failed | Quality gate failed: 0.1. |" in summary
    assert table in summary
    assert "Dry run: nothing published" in summary


def test_the_pipeline_summary_says_what_did_not_run(tmp_path: Path) -> None:
    summary = write_pipeline_summary(tmp_path, LINEAR_GATE="", TRANSFORMER_GATE="not-run")

    assert "| linear | unknown |" in summary
    assert "| transformer | not-run |" in summary
    assert "No comparison" in summary
    assert "| Linear tagger | not evaluated | not compared |" in summary
    assert "Dry run: nothing published" in summary


def test_the_pipeline_summary_says_when_no_candidate_was_versioned(tmp_path: Path) -> None:
    summary = write_pipeline_summary(
        tmp_path,
        RELEASE_TAG="",
        PRODUCTION="",
        COLLECTION="",
        RAW_QUESTIONS_BEFORE="",
        RAW_QUESTIONS_AFTER="",
    )

    assert "stopped before collecting" in summary
    assert "nothing published" in summary


def test_the_pipeline_summary_starts_with_a_passed_outcome(tmp_path: Path) -> None:
    write_comparison_artifact(tmp_path, passed=True)

    summary = write_pipeline_summary(tmp_path, TRANSFORMER_GATE="passed")

    assert summary.startswith("# Pipeline: Candidate v1.5.0\n\n**Outcome: passed**\n")
    assert "not compared" not in summary


def test_the_pipeline_summary_tells_a_regression_from_a_crashed_comparison(
    tmp_path: Path,
) -> None:
    regressed, crashed = tmp_path / "regressed", tmp_path / "crashed"
    write_comparison_artifact(regressed, passed=False)
    write_metrics_files(crashed)

    regression = write_pipeline_summary(regressed, TRANSFORMER_GATE="passed")
    crash = write_pipeline_summary(crashed, TRANSFORMER_GATE="passed")

    assert "**Outcome: rejected**\n\n- Comparison: The linear Tagger regresses" in regression
    assert "**Outcome: error**\n\n- Comparison: there is no comparison file" in crash


def test_the_pipeline_summary_shows_the_candidates_micro_f1_when_nothing_was_compared(
    tmp_path: Path,
) -> None:
    write_metrics_files(tmp_path)

    summary = write_pipeline_summary(tmp_path, TRANSFORMER_GATE="passed")

    assert "| Tagger | Candidate (v1.5.0) | Production release (v1.4.0) |" in summary
    assert "| Linear tagger | 0.5085 | not compared |" in summary
    assert "| Transformer tagger | 0.4900 | not compared |" in summary


def test_the_pipeline_summary_is_an_error_when_the_outcome_command_did_not_run(
    tmp_path: Path,
) -> None:
    summary = write_pipeline_summary(tmp_path, classify=False)

    assert "**Outcome: error**" in summary
    assert "could not be classified" in summary


# The real run of the pipeline. `gh` is a script answering from a table and logging its calls.

REAL_RUN = "${{ !inputs.dry_run }}"
REPOSITORY = "octo/tags"
RUNS = f"https://github.com/{REPOSITORY}/actions/runs"
PULL_REQUEST = f"https://github.com/{REPOSITORY}/pull/7"
WORKFLOW_ENV = {
    "GITHUB_SERVER_URL": "https://github.com",
    "GITHUB_REPOSITORY": REPOSITORY,
    "GITHUB_RUN_ID": "99",
    "GITHUB_REF_NAME": "main",
}


class FakeGitHub:
    """A `gh` on the PATH: the first answer whose key is in the call is printed. The `sleep` next to
    it exits with code 9, so that a script about to poll again stops there.

    An answer of ``None`` makes the call fail, as `gh` does, with the error's body on stdout.
    """

    def __init__(self, directory: Path, answers: dict[str, str | None] | None = None) -> None:
        self.directory = directory / "gh-bin"
        self.directory.mkdir()
        self.log = directory / "gh-calls.jsonl"
        self.log.touch()
        gh = self.directory / "gh"
        gh.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            f"answers = {answers or {}!r}\n"
            "args = sys.argv[1:]\n"
            "for index, arg in enumerate(args):\n"
            "    if arg == '--body-file':\n"
            "        args[index + 1] = open(args[index + 1], encoding='utf-8').read()\n"
            f"with open({str(self.log)!r}, 'a', encoding='utf-8') as log:\n"
            "    log.write(json.dumps([os.environ.get('GH_TOKEN', ''), *args]) + '\\n')\n"
            "for key, answer in answers.items():\n"
            "    if key in ' '.join(args):\n"
            '        print(\'{"message": "Server Error"}\' if answer is None else answer)\n'
            "        sys.exit(answer is None)\n",
            encoding="utf-8",
        )
        gh.chmod(0o755)
        sleep = self.directory / "sleep"
        sleep.write_text("#!/bin/sh\nexit 9\n", encoding="utf-8")
        sleep.chmod(0o755)

    @property
    def env(self) -> dict[str, str]:
        path = f"{self.directory}{os.pathsep}{os.environ['PATH']}"
        return {**WORKFLOW_ENV, "PATH": path, "GH_TOKEN": "default"}

    def calls(self, command: str) -> list[list[str]]:
        """The calls starting with ``command``, each one led by the token it was made with."""
        lines = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        return [line for line in lines if " ".join(line[1:]).startswith(command)]


def pipeline_step(job: str, name: str) -> dict[str, Any]:
    steps: list[dict[str, Any]] = load(PIPELINE)["jobs"][job]["steps"]
    return next(step for step in steps if step.get("name") == name)


START_CHECKS = ("Check the pipeline token", "Refuse to start while a rejected pull request is open")
CLEAN_UP = "Close what earlier runs left open"
OPEN = "Open the pull request"
COMMIT_DOCS = "Commit the documentation to the pull request"
WAIT = "Wait for the ci check"
REJECT = "Label the rejected pull request and say why"


def test_a_real_run_checks_the_token_and_the_rejected_pull_requests_before_anything_else() -> None:
    names = [step.get("name") for step in load(PIPELINE)["jobs"]["collect"]["steps"]]

    assert tuple(names[:2]) == START_CHECKS
    assert names.index("Compute the next version") < names.index(CLEAN_UP)
    assert names.index(CLEAN_UP) < names.index("Collect Questions")
    assert names.index("Upload the data statistics") < names.index(OPEN)


def test_the_steps_that_write_to_github_never_run_in_a_dry_run() -> None:
    writers = {
        (job_id, step["name"]): step["if"]
        for job_id, job in load(PIPELINE)["jobs"].items()
        for step in job.get("steps", [])
        if "secrets.PIPELINE_TOKEN" in str(step)
    }

    assert set(writers) == {
        ("collect", START_CHECKS[0]),
        ("collect", CLEAN_UP),
        ("collect", OPEN),
        ("docs", COMMIT_DOCS),
        ("verdict", REJECT),
    }
    assert all("!inputs.dry_run" in condition for condition in writers.values())
    assert pipeline_step("collect", START_CHECKS[1])["if"] == REAL_RUN
    text = (WORKFLOWS / PIPELINE).read_text(encoding="utf-8")
    writing = r"git .*push|gh label create|gh pr (?:create|close|comment)|--method (?:POST|DELETE)"
    in_writers = "".join(pipeline_step(job, name)["run"] for job, name in writers)
    assert len(re.findall(writing, text)) == len(re.findall(writing, in_writers)) > 0


def test_the_pipeline_never_merges_releases_or_deploys_yet() -> None:
    pipeline = load(PIPELINE)
    text = (WORKFLOWS / PIPELINE).read_text(encoding="utf-8")

    assert pipeline["permissions"] == {"contents": "read"}
    for job in pipeline["jobs"].values():
        assert set(job.get("permissions", {}).values()) <= {"read"}
    assert set(calls(pipeline)) == {TRAIN}
    for command in ("git tag", "gh pr merge", "gh release create"):
        assert command not in text


def test_a_real_run_can_only_merge_when_launched_from_main() -> None:
    merge = pipeline_step("verdict", "Say that merging is not implemented yet")
    stop = pipeline_step("verdict", "Stop before the merge")

    passed = "!inputs.dry_run && steps.outcome.outputs.name == 'passed'"
    assert merge["if"] == f"${{{{ {passed} && github.ref == 'refs/heads/main' }}}}"
    assert stop["if"] == f"${{{{ {passed} && github.ref != 'refs/heads/main' }}}}"
    assert "Candidate passed; merging is not implemented yet" in merge["run"]


def test_a_passed_run_launched_from_another_branch_stops_successfully(tmp_path: Path) -> None:
    script = step_script(PIPELINE, "verdict", "Stop before the merge")

    result = run_script(script, tmp_path, BRANCH="feat/x")

    assert result.returncode == 0
    assert "::notice::Launched from feat/x: real runs merge only from main" in result.stdout


def test_a_real_run_that_is_rejected_or_stops_on_an_error_fails(tmp_path: Path) -> None:
    step = pipeline_step("verdict", "Fail unless the Candidate passed")

    # Also when the outcome is unknown, because the classification itself crashed.
    assert step["if"] == "${{ !inputs.dry_run && steps.outcome.outputs.name != 'passed' }}"
    for name in ("rejected", "error", ""):
        outcome = f"**Outcome: {name}**\n\n- Why." if name else ""
        result = run_script(step["run"], tmp_path, NAME=name, OUTCOME=outcome)
        assert result.returncode == 1
        # The causes are in the annotation, on its only line.
        annotation = next(line for line in result.stdout.splitlines() if "::error" in line)
        assert f"Outcome: {name or 'error'}" in annotation
        assert ("- Why." in annotation) == bool(name)


def test_the_failure_annotation_escapes_the_outcome_as_github_expects(tmp_path: Path) -> None:
    script = step_script(PIPELINE, "verdict", "Fail unless the Candidate passed")
    outcome = "**Outcome: rejected**\r\n\n- Tagger 12% below, not %0A."

    result = run_script(script, tmp_path, NAME="rejected", OUTCOME=outcome)

    # A literal % must not read as an escape, so it is escaped first.
    annotation = next(line for line in result.stdout.splitlines() if "::error" in line)
    assert annotation.endswith("::**Outcome: rejected**%0D%0A%0A- Tagger 12%25 below, not %250A.")


def test_the_secrets_and_the_labels_of_the_pipeline_are_documented() -> None:
    text = (WORKFLOWS / PIPELINE).read_text(encoding="utf-8")
    guide = section(OPERATIONS.read_text(encoding="utf-8"), "Training and releasing")
    readers = [
        step["name"]
        for step in load(PIPELINE)["jobs"]["collect"]["steps"]
        if "secrets.STACKEXCHANGE_KEY" in str(step)
    ]

    assert set(re.findall(r"secrets\.(\w+)", text)) == {"STACKEXCHANGE_KEY", "PIPELINE_TOKEN"}
    assert readers == ["Collect Questions"]
    assert "gh secret set STACKEXCHANGE_KEY" in OPERATIONS.read_text(encoding="utf-8")
    assert "gh secret set PIPELINE_TOKEN" in guide
    assert "\n### The pipeline token\n" in guide  # named by the errors of the workflow
    for label in ("pipeline", "model-rejected"):
        assert f"gh label create {label} " in text or f'"{label}"' in text
        assert f"`{label}`" in guide


def test_a_real_run_without_the_token_fails_naming_the_secret(tmp_path: Path) -> None:
    script = step_script(PIPELINE, "collect", START_CHECKS[0])

    missing = run_script(script, tmp_path, PIPELINE_TOKEN="")

    assert missing.returncode == 1
    assert "PIPELINE_TOKEN" in missing.stdout and "docs/operations.md" in missing.stdout
    assert run_script(script, tmp_path, PIPELINE_TOKEN="token").returncode == 0


def test_a_real_run_is_refused_while_a_rejected_pull_request_is_open(tmp_path: Path) -> None:
    script = step_script(PIPELINE, "collect", START_CHECKS[1])
    blocked, free = tmp_path / "blocked", tmp_path / "free"
    blocked.mkdir()
    free.mkdir()

    refused = run_script(
        script, blocked, **FakeGitHub(blocked, {"model-rejected": PULL_REQUEST}).env
    )
    started = run_script(script, free, **FakeGitHub(free).env)

    assert refused.returncode == 1
    assert "::error::" in refused.stdout and PULL_REQUEST in refused.stdout
    assert started.returncode == 0


@pytest.fixture
def clone(tmp_path: Path) -> Path:
    """A clone of a repository with one commit on main, holding a small data/ and a README."""
    remote, clone = tmp_path / "remote.git", tmp_path / "clone"
    git(tmp_path, "init", "--quiet", "--bare", "--initial-branch=main", str(remote))
    git(tmp_path, "clone", "--quiet", str(remote), str(clone))
    git(clone, "config", "user.name", "Test")
    git(clone, "config", "user.email", "test@example.com")
    git(clone, "switch", "--quiet", "--create", "main")
    (clone / "data" / "splits").mkdir(parents=True)
    (clone / "data" / "stackoverflow_posts.csv").write_text("old\n")
    (clone / "data" / "splits" / "test.jsonl").write_text("old\n")
    (clone / "docs" / "images" / "report").mkdir(parents=True)
    for file in ("README.md", "docs/report.md", "docs/operations.md", "docs/images/report/a.png"):
        (clone / file).write_text("old\n")
    (clone / ".gitignore").write_text("data/prepared/\n/metrics/\n")
    git(clone, "add", ".")
    git(clone, "commit", "--quiet", "--message", "first")
    git(clone, "push", "--quiet", "origin", "main")
    return clone


def git_output(repo: Path, *args: str) -> str:
    result = run("git", *args, cwd=repo)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def remote_branches(clone: Path) -> set[str]:
    refs = git_output(clone, "ls-remote", "--heads", "origin").splitlines()
    return {line.split("refs/heads/", 1)[1] for line in refs}


def clean_up(clone: Path, github: FakeGitHub) -> subprocess.CompletedProcess[str]:
    script = step_script(PIPELINE, "collect", CLEAN_UP)
    return run_script(script, clone, **github.env, PIPELINE_TOKEN="pipeline", RELEASE_TAG="v1.6.0")


@pytest.mark.parametrize(
    ("conclusion", "ended"),
    [("failure", "stopped with an error"), ("success", "passed without merging")],
)
def test_a_real_run_closes_the_pull_requests_earlier_runs_left_open(
    tmp_path: Path, clone: Path, conclusion: str, ended: str
) -> None:
    left = "7\tpipeline/v1.5.0\tfalse\t42\n8\tpipeline/v1.5.0\ttrue\t"
    github = FakeGitHub(tmp_path, {"pr list --state open --limit": left, "runs/42": conclusion})

    result = clean_up(clone, github)

    assert result.returncode == 0, result.stdout + result.stderr
    left_by_run, left_by_unknown = github.calls("pr close")
    assert left_by_run == [
        "pipeline",
        *("pr", "close", "7", "--comment"),
        f"Closed: left open by run {RUNS}/42, which {ended}; replaced by run {RUNS}/99.",
    ]
    assert "left open by an earlier run, which stopped with an error" in left_by_unknown[-1]
    # The branch of a fork is not the pipeline's to delete.
    (deletion,) = github.calls("api --method DELETE")
    assert deletion[0] == "pipeline"
    assert deletion[-1] == f"repos/{REPOSITORY}/git/refs/heads/pipeline/v1.5.0"


def test_a_real_run_deletes_a_leftover_branch_of_its_version_without_a_pull_request(
    tmp_path: Path, clone: Path
) -> None:
    git(clone, "push", "--quiet", "origin", "main:refs/heads/pipeline/v1.6.0")
    github = FakeGitHub(tmp_path)

    result = clean_up(clone, github)

    assert result.returncode == 0, result.stdout + result.stderr
    (deletion,) = github.calls("api --method DELETE")
    assert deletion[-1] == f"repos/{REPOSITORY}/git/refs/heads/pipeline/v1.6.0"


def test_a_real_run_never_deletes_the_branch_of_an_open_pull_request_it_did_not_close(
    tmp_path: Path, clone: Path
) -> None:
    git(clone, "push", "--quiet", "origin", "main:refs/heads/pipeline/v1.6.0")
    github = FakeGitHub(tmp_path, {"--head pipeline/v1.6.0": PULL_REQUEST})

    result = clean_up(clone, github)

    assert result.returncode == 1
    assert "::error::" in result.stdout and PULL_REQUEST in result.stdout
    assert github.calls("api --method DELETE") == []


def test_a_real_run_with_nothing_left_over_closes_and_deletes_nothing(
    tmp_path: Path, clone: Path
) -> None:
    github = FakeGitHub(tmp_path)

    result = clean_up(clone, github)

    assert result.returncode == 0, result.stdout + result.stderr
    assert github.calls("pr close") == github.calls("api --method DELETE") == []


def open_pull_request(clone: Path, github: FakeGitHub, *, branch: str = "main") -> dict[str, str]:
    (clone / "data" / "stackoverflow_posts.csv").write_text("grown\n")
    (clone / "data" / "splits" / "test.jsonl").write_text("extended\n")
    (clone / "data" / "prepared").mkdir()
    (clone / "data" / "prepared" / "questions.jsonl").write_text("regenerated by prepare\n")
    (clone / "metrics").mkdir()
    stats = {
        "schema_version": 1,
        "raw_questions_before": 4200,
        "raw_questions_after": 5180,
        "questions_requested": 1000,
        "questions_collected": 1003,
        "questions_appended": 980,
    }
    (clone / "metrics" / "data-stats.json").write_text(json.dumps(stats))
    output = clone / "metrics" / "output"
    env = {**github.env, "GITHUB_REF_NAME": branch, "GH_TOKEN": "pipeline"}
    result = run_script(
        step_script(PIPELINE, "collect", OPEN),
        clone,
        **env,
        RELEASE_TAG="v1.6.0",
        PRODUCTION="v1.5.0",
        DATA_STATS="metrics/data-stats.json",
        BRANCH=branch,
        GITHUB_OUTPUT=str(output),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return step_outputs(output)


def test_a_real_run_opens_a_labelled_pull_request_with_the_grown_data(
    tmp_path: Path, clone: Path
) -> None:
    github = FakeGitHub(tmp_path, {"label list": "pipeline", "pr create": PULL_REQUEST})

    outputs = open_pull_request(clone, github)

    git(clone, "fetch", "--quiet", "origin")
    head = git_output(clone, "rev-parse", "origin/pipeline/v1.6.0")
    assert outputs == {"commit": head, "url": PULL_REQUEST}
    assert git_output(clone, "rev-parse", f"{head}^") == git_output(clone, "rev-parse", "main")
    assert git_output(clone, "diff", "--name-only", "main", head).splitlines() == [
        "data/splits/test.jsonl",
        "data/stackoverflow_posts.csv",
    ]
    (create,) = github.calls("pr create")
    options = dict(zip(create[3::2], create[4::2], strict=True))
    title = "chore(data): add 980 Questions for v1.6.0"
    assert options["--title"] == title == git_output(clone, "log", "-1", "--format=%s", head)
    assert options["--base"] == "main"
    assert options["--head"] == "pipeline/v1.6.0"
    assert options["--label"] == "pipeline"
    body = options["--body-file"]
    for text in ("v1.6.0", "v1.5.0", "4,200", "5,180", "1,000", "1,003", "980", f"{RUNS}/99"):
        assert text in body
    assert "Launched from" not in body
    assert not re.search(r"(?i)\b(clos|fix|resolv)\w* #", body)
    # Only the label that does not exist yet is created.
    assert [call[3] for call in github.calls("label create")] == ["model-rejected"]


def test_the_pull_request_of_a_run_launched_from_another_branch_names_it(
    tmp_path: Path, clone: Path
) -> None:
    github = FakeGitHub(tmp_path, {"pr create": PULL_REQUEST})

    open_pull_request(clone, github, branch="feat/x")

    (create,) = github.calls("pr create")
    assert "Launched from the branch `feat/x`" in create[create.index("--body-file") + 1]


def test_the_pipeline_trains_a_dry_run_on_its_artifact_and_a_real_run_on_the_pull_request() -> None:
    pipeline = load(PIPELINE)
    _, train = job_calling(pipeline, TRAIN)
    (upload,) = [
        step
        for step in steps_using(PIPELINE, "collect", "actions/upload-artifact")
        if step["with"]["path"] == "data/"
    ]

    assert train["needs"] == "collect"
    assert train["with"] == {
        "release_tag": "${{ needs.collect.outputs.release_tag }}",
        # Empty in a dry run: the train block then checks out the launching commit.
        "ref": "${{ needs.collect.outputs.commit }}",
        "data_artifact": (
            "${{ inputs.dry_run "
            "&& format('pipeline-data-{0}', needs.collect.outputs.release_tag) || '' }}"
        ),
    }
    assert pipeline["jobs"]["collect"]["outputs"]["commit"] == (
        "${{ steps.pull_request.outputs.commit }}"
    )
    assert pipeline_step("collect", OPEN)["id"] == "pull_request"
    assert upload["with"]["name"] == "pipeline-data-${{ steps.version.outputs.release_tag }}"


def test_a_real_run_commits_the_documentation_on_top_of_the_trained_commit(
    tmp_path: Path, clone: Path
) -> None:
    open_pull_request(clone, FakeGitHub(tmp_path, {"pr create": PULL_REQUEST}))
    trained = git_output(clone, "rev-parse", "HEAD")
    git(clone, "switch", "--quiet", "--detach", trained)  # as the docs job checks it out
    (clone / "docs" / "report-data" / "v1.6.0").mkdir(parents=True)
    written = {
        "README.md",
        "docs/images/report/b.png",
        "docs/operations.md",
        "docs/report-data/v1.6.0/linear-metrics.json",
        "docs/report.md",
    }
    for file in written:
        (clone / file).write_text("regenerated\n")
    (clone / "stray.txt").write_text("not documentation\n")
    output = clone / "metrics" / "docs-output"

    result = run_script(
        step_script(PIPELINE, "docs", COMMIT_DOCS),
        clone,
        **WORKFLOW_ENV,
        RELEASE_TAG="v1.6.0",
        GITHUB_OUTPUT=str(output),
    )

    assert result.returncode == 0, result.stdout + result.stderr
    git(clone, "fetch", "--quiet", "origin")
    head = git_output(clone, "rev-parse", "origin/pipeline/v1.6.0")
    outputs = step_outputs(output)
    assert outputs["commit"] == head
    assert int(outputs["pushed_at"]) > 0
    assert git_output(clone, "rev-parse", f"{head}^") == trained
    assert set(git_output(clone, "diff", "--name-only", trained, head).splitlines()) == written


def wait_for_ci(tmp_path: Path, answer: str | None, *, pushed: int) -> tuple[int, str, str]:
    """The exit code, conclusion and log of the wait, ``pushed`` seconds after the push."""
    github = FakeGitHub(tmp_path, {"check-runs": answer})
    output = tmp_path / "output"
    output.touch()
    result = run_script(
        step_script(PIPELINE, "wait-ci", WAIT),
        tmp_path,
        **github.env,
        COMMIT="abc",
        PUSHED_AT=str(int(time.time()) - pushed),
        GITHUB_OUTPUT=str(output),
    )
    assert f"repos/{REPOSITORY}/commits/abc/check-runs" in github.calls("api")[0][2]
    return result.returncode, step_outputs(output).get("conclusion", ""), result.stdout


@pytest.mark.parametrize(
    ("answer", "pushed", "code", "conclusion"),
    [
        ("completed success", 10, 0, "success"),
        ("completed failure", 10, 1, "failure"),
        ("completed cancelled", 10, 1, "cancelled"),
        ("completed timed_out", 10, 1, "timed-out"),
        ("completed stale", 10, 1, "cancelled"),
        ("in_progress null", 1801, 1, "timed-out"),
        ("", 301, 1, "missing"),
        (None, 301, 1, "missing"),
    ],
)
def test_the_wait_ends_with_the_conclusion_of_the_ci_check(
    tmp_path: Path, answer: str | None, pushed: int, code: int, conclusion: str
) -> None:
    assert wait_for_ci(tmp_path, answer, pushed=pushed)[:2] == (code, conclusion)


@pytest.mark.parametrize(
    ("answer", "pushed"), [("", 200), ("queued null", 400), ("in_progress null", 1700)]
)
def test_the_wait_goes_on_while_the_ci_check_may_still_conclude(
    tmp_path: Path, answer: str, pushed: int
) -> None:
    # The fake `sleep` stops the script with code 9: it was about to poll again.
    assert wait_for_ci(tmp_path, answer, pushed=pushed)[:2] == (9, "")


def test_a_missing_ci_check_points_to_the_token_section_of_the_guide(tmp_path: Path) -> None:
    _, _, log = wait_for_ci(tmp_path, "", pushed=301)

    assert "::error::" in log
    assert "PIPELINE_TOKEN" in log and '"The pipeline token"' in log


def test_only_a_real_run_that_committed_its_documentation_waits_for_ci() -> None:
    job = load(PIPELINE)["jobs"]["wait-ci"]

    assert job["if"] == ("${{ !cancelled() && !inputs.dry_run && needs.docs.result == 'success' }}")
    assert pipeline_step("wait-ci", WAIT)["env"]["COMMIT"] == "${{ needs.docs.outputs.commit }}"
    # Named `ci`, it would pass for the required check of the launching commit.
    assert job["name"] != "ci"


def test_the_verdict_job_classifies_the_outcome_whatever_failed_before() -> None:
    job = load(PIPELINE)["jobs"]["verdict"]
    steps = job["steps"]
    (index,) = [i for i, step in enumerate(steps) if "so-tagger outcome" in step.get("run", "")]

    assert steps[index]["id"] == "outcome"
    assert steps[index]["env"] == {
        "DRY_RUN": "${{ inputs.dry_run }}",
        "LINEAR_GATE": "${{ needs.train.outputs.linear_gate }}",
        "TRANSFORMER_GATE": "${{ needs.train.outputs.transformer_gate }}",
        "CI_CONCLUSION": "${{ needs.wait-ci.outputs.conclusion }}",
    }
    # The checkout empties the workspace: it comes before the downloads the command reads.
    assert steps[0]["uses"].startswith("actions/checkout@")
    assert all(step["continue-on-error"] is True for step in steps[: index + 1])
    assert set(job["needs"]) == {"collect", "train", "compare", "docs", "wait-ci"}
    summary = pipeline_step("summary", "Write the summary")
    assert "verdict" in load(PIPELINE)["jobs"]["summary"]["needs"]
    assert summary["env"]["OUTCOME"] == "${{ needs.verdict.outputs.outcome }}"
    assert summary["env"]["GATES"] == "${{ needs.verdict.outputs.gates }}"


@pytest.mark.parametrize(
    ("dry_run", "ci", "name"),
    [
        ("true", "", "passed"),
        ("false", "success", "passed"),
        ("false", "failure", "rejected"),
        ("false", "missing", "error"),
        ("false", "", "error"),  # the wait never ran: a real run cannot pass without CI
    ],
)
def test_ci_is_part_of_the_outcome_of_a_real_run_only(
    tmp_path: Path, dry_run: str, ci: str, name: str
) -> None:
    write_comparison_artifact(tmp_path, passed=True)

    outputs = classify_outcome(
        tmp_path, LINEAR_GATE="passed", TRANSFORMER_GATE="passed", DRY_RUN=dry_run, CI_CONCLUSION=ci
    )

    assert outputs["name"] == name


def reject(tmp_path: Path, **evidence: str) -> str:
    """The comment left on a rejected pull request, once it is labelled."""
    outputs = classify_outcome(tmp_path, **evidence)
    assert outputs["name"] == "rejected"
    github = FakeGitHub(tmp_path)
    result = run_script(
        step_script(PIPELINE, "verdict", REJECT),
        tmp_path,
        **{**github.env, "GH_TOKEN": "pipeline"},
        PULL_REQUEST=PULL_REQUEST,
        OUTCOME=outputs["outcome"],
        GATES=outputs["gates"],
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (label,) = github.calls("api --method POST")
    assert label[4] == f"repos/{REPOSITORY}/issues/7/labels"
    assert label[-1] == "labels[]=model-rejected"
    (comment,) = github.calls("pr comment")
    assert comment[3] == PULL_REQUEST
    return comment[-1]


def test_a_regression_is_explained_on_the_pull_request_with_the_comparison(tmp_path: Path) -> None:
    write_comparison_artifact(tmp_path, passed=False)

    comment = reject(
        tmp_path,
        DRY_RUN="false",
        LINEAR_GATE="passed",
        TRANSFORMER_GATE="passed",
        CI_CONCLUSION="failure",
    )

    assert comment.startswith("**Outcome: rejected**")
    assert "- Comparison: The linear Tagger regresses" in comment
    assert "the quality gates passed and the comparison failed" in comment
    assert "## The table of the comparison" in comment
    assert "| Tagger | Verdict | Detail |" not in comment
    assert f"{RUNS}/99" in comment


def test_a_rejection_without_a_comparison_is_explained_with_the_gate_table(tmp_path: Path) -> None:
    (tmp_path / "gate").mkdir()
    (tmp_path / "gate" / "linear.txt").write_text("Error: Quality gate failed: 0.1.\n")

    comment = reject(
        tmp_path,
        DRY_RUN="false",
        LINEAR_GATE="failed",
        TRANSFORMER_GATE="passed",
        CI_CONCLUSION="success",
    )

    assert "- Quality gate: the linear Tagger failed." in comment
    assert "| linear | failed | Quality gate failed: 0.1. |" in comment


def test_only_a_rejected_real_run_labels_and_comments_on_its_pull_request() -> None:
    assert pipeline_step("verdict", REJECT)["if"] == (
        "${{ !cancelled() && !inputs.dry_run && steps.outcome.outputs.name == 'rejected' }}"
    )


def test_the_summary_of_a_real_run_links_the_pull_request_and_gives_the_ci_conclusion(
    tmp_path: Path,
) -> None:
    write_comparison_artifact(tmp_path, passed=True)

    summary = write_pipeline_summary(
        tmp_path,
        DRY_RUN="false",
        TRANSFORMER_GATE="passed",
        BRANCH="feat/x",
        PULL_REQUEST=PULL_REQUEST,
        CI_CONCLUSION="success",
    )

    assert "**Outcome: passed**" in summary
    assert "**Real run**, launched from the branch `feat/x`" in summary
    assert PULL_REQUEST in summary
    assert "CI on the pull request: success." in summary
    assert "ry run" not in summary
    assert "## The table of the comparison" in summary


def test_the_summary_of_a_real_run_says_when_it_opened_no_pull_request(tmp_path: Path) -> None:
    summary = write_pipeline_summary(tmp_path, DRY_RUN="false", RELEASE_TAG="")

    assert "**Real run**" in summary and "launched from" not in summary
    assert "No pull request was opened" in summary
    assert "not waited for" in summary
