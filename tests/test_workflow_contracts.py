"""Seam 10 style: the CT and deployment workflows, read as GitHub reads them.

A workflow run cannot be started from the tests: they check the contracts between the manual CT
entry point, its two reusable building blocks (train and publish) and the CD workflow, so that a
change on either side of a `workflow_call` cannot silently break a training run or a Release.
They also check the Render deployment's inputs, and its secrets against those the operations
guide tells the maintainer to create.
"""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from so_tagger.release import release_notes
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


PIPELINE = "pipeline.yml"


def step_runs(workflow: Workflow) -> list[str]:
    """The shell of every step of every job of a workflow, in file order."""
    return [
        step.get("run", "") for job in workflow["jobs"].values() for step in job.get("steps", [])
    ]


def test_the_pipeline_is_launched_by_hand_with_a_number_of_questions_and_a_dry_run() -> None:
    triggers = load(PIPELINE)["on"]

    assert set(triggers) == {"workflow_dispatch"}
    inputs = {
        name: {key: value for key, value in spec.items() if key != "description"}
        for name, spec in triggers["workflow_dispatch"]["inputs"].items()
    }
    # An empty n_questions leaves `collect` to take `default_questions` from config.toml.
    assert inputs == {
        "n_questions": {"required": False, "type": "string", "default": ""},
        "dry_run": {"required": False, "type": "boolean", "default": True},
    }


def test_the_pipeline_holds_the_ct_concurrency_group_without_cancellation() -> None:
    assert load(PIPELINE)["concurrency"] == {"group": "ct", "cancel-in-progress": False}


def test_the_pipeline_checks_inputs_and_caps_before_computing_the_version_and_collecting() -> None:
    shell = "\n".join(step_runs(load(PIPELINE)))
    order = [
        '"$DRY_RUN" != "true"',
        "so-tagger collect --check-only",
        "so-tagger next-version",
        'so-tagger collect "',
        "so-tagger prepare",
        "so-tagger split",
    ]

    positions = [shell.index(command) for command in order]
    assert positions == sorted(positions)


def test_the_pipeline_trains_the_candidate_through_the_train_block_on_the_grown_data() -> None:
    pipeline = load(PIPELINE)
    _, train = job_calling(pipeline, TRAIN)
    declared = load(TRAIN)["on"]["workflow_call"]["inputs"]

    assert set(train["with"]) <= set(declared)
    assert {name for name, spec in declared.items() if spec.get("required")} <= set(train["with"])
    assert train["with"]["release_tag"].startswith("${{ needs.")
    assert train["with"]["data_artifact"].startswith("${{ needs.")


def test_the_train_block_takes_the_data_to_train_on_as_an_optional_artifact() -> None:
    inputs = load(TRAIN)["on"]["workflow_call"]["inputs"]

    assert inputs["data_artifact"] == {
        "description": inputs["data_artifact"]["description"],
        "required": False,
        "type": "string",
        "default": "",
    }


def test_the_pipeline_compares_the_candidate_with_the_production_release() -> None:
    pipeline = load(PIPELINE)
    train_id, _ = job_calling(pipeline, TRAIN)
    compare = next(
        job
        for job in pipeline["jobs"].values()
        if any("so-tagger compare" in step.get("run", "") for step in job.get("steps", []))
    )

    assert train_id in compare["needs"]
    runs = "".join(step.get("run", "") for step in compare["steps"])
    assert "gh release download" in runs
    assert "so-tagger docs" in runs


def test_the_pipeline_reads_only_the_stackexchange_key_documented_in_the_operations_guide() -> None:
    text = (WORKFLOWS / PIPELINE).read_text(encoding="utf-8")
    collecting = section(OPERATIONS.read_text(encoding="utf-8"), "Collecting Questions")

    assert set(re.findall(r"secrets\.(\w+)", text)) == {"STACKEXCHANGE_KEY"}
    assert "gh secret set STACKEXCHANGE_KEY" in collecting


def test_a_dry_run_publishes_nothing() -> None:
    # Only dry runs exist for now: no push, pull request, tag, Release or deployment.
    pipeline = load(PIPELINE)
    text = (WORKFLOWS / PIPELINE).read_text(encoding="utf-8")

    assert set(calls(pipeline)) == {TRAIN}
    assert pipeline["permissions"] == {"contents": "read"}
    for job in pipeline["jobs"].values():
        assert set(job.get("permissions", {}).values()) <= {"read"}
    for command in ("git push", "gh pr ", "gh release create", "git tag", "PIPELINE_TOKEN"):
        assert command not in text
