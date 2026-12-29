"""Seam 10 style: the CT and deployment workflows, read as GitHub reads them.

A workflow run cannot be started from the tests: they check the contracts between the manual CT
entry point, its two reusable building blocks (train and publish) and the CD workflow, so that a
change on either side of a `workflow_call` cannot silently break a training run or a Release.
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

    assert set(load(PUBLISH)["on"]) == {"workflow_call"}
    assert {name for name, spec in call["inputs"].items() if spec["required"]} == {
        "run_id",
        "release_tag",
        "target",
    }
    assert "released" in call["outputs"]


def test_the_publish_block_takes_what_the_pipeline_release_notes_add_as_optional_inputs() -> None:
    inputs = load(PUBLISH)["on"]["workflow_call"]["inputs"]

    for name in ("comparison_artifact", "pull_request_url", "demo_url"):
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
    for option in ("--release-tag", "--repository", "--run-url", "--comparison"):
        assert option in runs[render]
    assert "--notes-file release-notes.md" in runs[create]
    # The train run's notes are not reused: the publish block renders its own.
    assert "release-notes.md" not in "".join(runs[:render])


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
        # `uv run so-tagger ...` runs the real CLI of this checkout; `gh` lists the Releases.
        self.bin.mkdir()
        uv = self.bin / "uv"
        uv.write_text(
            f'#!/bin/sh\n[ "$1" = run ] && [ "$2" = so-tagger ] || exit 2\nshift 2\n'
            f'exec {SO_TAGGER} "$@"\n',
            encoding="utf-8",
        )
        gh = self.bin / "gh"
        gh.write_text('#!/bin/sh\nprintf "%s" "$FAKE_LATEST_RELEASE"\n', encoding="utf-8")
        for tool in (uv, gh):
            tool.chmod(0o755)

    def commit(self, message: str) -> None:
        git(self.repo, "add", "--all")
        git(self.repo, "-c", "user.name=t", "-c", "user.email=t@example.com",
            "commit", "--quiet", "--message", message)  # fmt: skip

    def release(self) -> None:
        so_tagger(self.repo, "prepare")
        so_tagger(self.repo, "split")
        self.commit("v1.0.0")
        git(self.repo, "tag", "v1.0.0")

    def collect_and_extend(self) -> None:
        """Grow the raw dataset to the whole fixture and commit the append-only split."""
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
