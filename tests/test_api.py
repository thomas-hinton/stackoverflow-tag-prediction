"""Seam 1: the HTTP API, driven in process with Taggers trained on the fixture dataset.

The Transformer tagger is fine-tuned from a tiny local checkpoint; its tests skip themselves
without the `transformer` extra.
"""

import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from so_tagger import __version__
from so_tagger.api import (
    MAX_TITLE_LENGTH,
    SuggestRequest,
    TaggerKind,
    create_app,
    load_taggers,
)
from so_tagger.cli import app as cli_app
from so_tagger.taggers import TAGGER_KINDS, Tagger, TaggerError
from tests.conftest import FIXTURE_SUPPORTED_TAGS, RELEASE_TAG

TITLE = "How do I parse JSON in Python?"
OFF_TOPIC_TITLE = "Hello, how are you?"


@pytest.fixture(scope="module")
def client(released_linear_tagger: Tagger) -> TestClient:
    return TestClient(create_app({"linear": released_linear_tagger}))


@pytest.fixture(scope="module")
def both_taggers(
    released_linear_tagger: Tagger, released_transformer_tagger: Tagger
) -> dict[str, Tagger]:
    return {"linear": released_linear_tagger, "transformer": released_transformer_tagger}


@pytest.fixture(scope="module")
def client_with_both(both_taggers: dict[str, Tagger]) -> TestClient:
    return TestClient(create_app(both_taggers))


@pytest.fixture(scope="module")
def client_without_taggers() -> TestClient:
    return TestClient(create_app({}))


def suggest(client: TestClient, payload: dict[str, Any], expected_status: int = 200) -> Any:
    response = client.post("/suggest", json=payload)
    assert response.status_code == expected_status, response.text
    return response.json()


def error_messages(body: Any) -> str:
    return " ".join(error["msg"] for error in body["detail"])


def assert_valid_suggestion_list(body: Any) -> None:
    """The Top tags, split at the Score cut-off the answer echoes."""
    assert set(body) == {"tagger", "version", "score_cutoff", "suggestions", "below_cutoff"}
    cutoff = body["score_cutoff"]
    top_tags = body["suggestions"] + body["below_cutoff"]
    # Five Top tags, or every Supported tag: the fixture Taggers support only four.
    assert sorted(t["tag"] for t in top_tags) == sorted(FIXTURE_SUPPORTED_TAGS)
    for top_tag in top_tags:
        assert set(top_tag) == {"tag", "score"}
        assert 0.0 <= top_tag["score"] <= 1.0
    assert all(s["score"] >= cutoff for s in body["suggestions"])
    assert all(t["score"] < cutoff for t in body["below_cutoff"])
    for ranked in (body["suggestions"], body["below_cutoff"]):
        keys = [(-t["score"], t["tag"]) for t in ranked]
        assert keys == sorted(keys)


def test_without_a_tagger_the_linear_tagger_answers(client: TestClient) -> None:
    body = suggest(client, {"title": TITLE})

    assert body["tagger"] == "linear"
    assert body["version"] == RELEASE_TAG
    assert_valid_suggestion_list(body)


def test_the_linear_tagger_can_be_asked_explicitly(client: TestClient) -> None:
    body = suggest(client, {"title": TITLE, "tagger": "linear"})

    assert body["tagger"] == "linear"
    assert_valid_suggestion_list(body)


def test_without_a_score_cutoff_the_tuned_cutoff_splits_the_top_tags(
    client: TestClient, linear_tagger: Tagger
) -> None:
    body = suggest(client, {"title": TITLE})

    expected = linear_tagger.suggest(TITLE)
    assert body["score_cutoff"] == linear_tagger.score_cutoff
    assert body["suggestions"] == [{"tag": s.tag, "score": s.score} for s in expected.suggestions]
    assert body["below_cutoff"] == [{"tag": s.tag, "score": s.score} for s in expected.below_cutoff]


# The fixture Linear tagger scores this Title python 0.944, sql 0.075, javascript 0.061 and
# css 0.046, with a Tuned cut-off of 0.49.
@pytest.mark.parametrize(
    ("score_cutoff", "suggested", "below"),
    [
        (0.8, ["python"], ["sql", "javascript", "css"]),
        (0.05, ["python", "sql", "javascript"], ["css"]),
    ],
)
def test_a_chosen_score_cutoff_splits_the_top_tags_at_that_cutoff(
    client: TestClient, score_cutoff: float, suggested: list[str], below: list[str]
) -> None:
    body = suggest(client, {"title": TITLE, "score_cutoff": score_cutoff})

    assert body["score_cutoff"] == score_cutoff
    assert [s["tag"] for s in body["suggestions"]] == suggested
    assert [t["tag"] for t in body["below_cutoff"]] == below
    assert_valid_suggestion_list(body)


def test_a_null_score_cutoff_is_the_tuned_cutoff(client: TestClient) -> None:
    assert suggest(client, {"title": TITLE, "score_cutoff": None}) == suggest(
        client, {"title": TITLE}
    )


def test_a_score_cutoff_of_zero_suggests_every_top_tag(client: TestClient) -> None:
    body = suggest(client, {"title": TITLE, "score_cutoff": 0})

    assert len(body["suggestions"]) == len(FIXTURE_SUPPORTED_TAGS)
    assert body["below_cutoff"] == []
    assert_valid_suggestion_list(body)


def test_a_score_cutoff_above_every_score_suggests_nothing(client: TestClient) -> None:
    body = suggest(client, {"title": OFF_TOPIC_TITLE, "score_cutoff": 1})

    assert body["score_cutoff"] == 1.0
    assert body["suggestions"] == []
    assert len(body["below_cutoff"]) == len(FIXTURE_SUPPORTED_TAGS)
    assert_valid_suggestion_list(body)


@pytest.mark.parametrize(
    ("score_cutoff", "reason"),
    [
        (-0.1, "greater than or equal to 0"),
        (1.1, "less than or equal to 1"),
        ("high", "valid number"),
        ("0.5", "valid number"),
        (True, "valid number"),
    ],
    ids=["negative", "above-one", "word", "numeric-string", "boolean"],
)
def test_a_score_cutoff_out_of_range_or_not_a_number_is_rejected(
    client: TestClient, score_cutoff: Any, reason: str
) -> None:
    body = suggest(client, {"title": TITLE, "score_cutoff": score_cutoff}, expected_status=422)

    assert reason in error_messages(body)
    assert body["detail"][0]["loc"] == ["body", "score_cutoff"]


def test_the_title_is_stripped_before_scoring(client: TestClient) -> None:
    assert suggest(client, {"title": f"  \t{TITLE}\n "}) == suggest(client, {"title": TITLE})


def test_an_off_topic_title_still_gets_its_top_tags(client: TestClient) -> None:
    assert_valid_suggestion_list(suggest(client, {"title": OFF_TOPIC_TITLE}))


@pytest.mark.parametrize("title", ["", "   \t\n "], ids=["empty", "whitespace-only"])
def test_an_empty_title_is_rejected(client: TestClient, title: str) -> None:
    body = suggest(client, {"title": title}, expected_status=422)

    assert "must not be empty" in error_messages(body)


def test_a_title_of_the_maximum_length_is_accepted(client: TestClient) -> None:
    assert_valid_suggestion_list(suggest(client, {"title": "a" * MAX_TITLE_LENGTH}))


def test_a_too_long_title_is_rejected(client: TestClient) -> None:
    body = suggest(client, {"title": "a" * (MAX_TITLE_LENGTH + 1)}, expected_status=422)

    assert f"at most {MAX_TITLE_LENGTH} characters" in error_messages(body)


def test_a_missing_title_is_rejected(client: TestClient) -> None:
    suggest(client, {"tagger": "linear"}, expected_status=422)


def test_an_unknown_tagger_is_rejected_with_the_valid_names(client: TestClient) -> None:
    body = suggest(client, {"title": TITLE, "tagger": "bert"}, expected_status=422)

    message = error_messages(body)
    for kind in TAGGER_KINDS:
        assert f"'{kind}'" in message


@pytest.mark.parametrize("extra", [{}, {"score_cutoff": 0.5}], ids=["tuned", "chosen"])
def test_a_known_but_unloaded_tagger_is_unavailable(
    client: TestClient, extra: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    payload = {"title": TITLE, "tagger": "transformer", **extra}
    with caplog.at_level(logging.INFO, logger="so_tagger.api"):
        body = suggest(client, payload, expected_status=503)

    assert body["detail"] == "The transformer Tagger is not loaded on this server."
    line = json.loads(caplog.records[-1].getMessage())
    assert line["score_cutoff"] == extra.get("score_cutoff")
    assert line["score_cutoff_origin"] == ("chosen" if extra else None)
    assert line["n_suggestions"] is None


def test_the_transformer_tagger_answers_when_asked(
    client_with_both: TestClient, transformer_tagger: Tagger
) -> None:
    body = suggest(client_with_both, {"title": TITLE, "tagger": "transformer"})

    assert body["tagger"] == "transformer"
    assert body["version"] == RELEASE_TAG
    assert_valid_suggestion_list(body)
    expected = transformer_tagger.suggest(TITLE)
    assert body["score_cutoff"] == transformer_tagger.score_cutoff
    top_tags = body["suggestions"] + body["below_cutoff"]
    assert [s["tag"] for s in top_tags] == [s.tag for s in expected.top_tags]
    assert [s["score"] for s in top_tags] == pytest.approx([s.score for s in expected.top_tags])


def test_with_both_taggers_loaded_the_default_is_still_linear(
    client_with_both: TestClient,
) -> None:
    assert suggest(client_with_both, {"title": TITLE})["tagger"] == "linear"


def test_health_lists_both_loaded_taggers_with_their_versions(
    client_with_both: TestClient,
) -> None:
    response = client_with_both.get("/health")

    assert response.status_code == 200
    loaded = {
        "loaded": True,
        "version": RELEASE_TAG,
        "n_supported_tags": len(FIXTURE_SUPPORTED_TAGS),
    }
    assert response.json() == {
        "status": "ok",
        "taggers": {"linear": loaded, "transformer": loaded},
    }


def test_removing_the_transformer_tagger_makes_it_unavailable_again(
    both_taggers: dict[str, Tagger],
) -> None:
    registry = {kind: t for kind, t in both_taggers.items() if kind != "transformer"}
    client = TestClient(create_app(registry))

    suggest(client, {"title": TITLE, "tagger": "transformer"}, expected_status=503)
    assert client.get("/health").json()["taggers"]["transformer"]["loaded"] is False


def test_concurrent_requests_get_the_same_answers_as_sequential_ones(
    client_with_both: TestClient,
) -> None:
    titles = [TITLE, OFF_TOPIC_TITLE, "Center a div with CSS flexbox", "SQL join two tables"]
    payloads = [{"title": t, "tagger": k} for t in titles for k in TAGGER_KINDS]
    expected = [suggest(client_with_both, payload) for payload in payloads]

    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(lambda p: suggest(client_with_both, p), payloads * 8))

    assert answers == expected * 8


def test_the_latency_is_logged_per_tagger(
    client_with_both: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="so_tagger.api"):
        for kind in TAGGER_KINDS:
            suggest(client_with_both, {"title": TITLE, "tagger": kind})

    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "so_tagger.api"]
    assert [line["tagger"] for line in lines] == list(TAGGER_KINDS)
    assert [line["version"] for line in lines] == [RELEASE_TAG] * len(TAGGER_KINDS)
    assert all(line["latency_ms"] >= 0 for line in lines)


def test_the_known_kinds_of_the_api_are_the_tagger_kinds() -> None:
    assert get_args(TaggerKind) == TAGGER_KINDS


def test_health_lists_every_tagger_with_the_version_of_its_release(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "taggers": {
            "linear": {
                "loaded": True,
                "version": RELEASE_TAG,
                "n_supported_tags": len(FIXTURE_SUPPORTED_TAGS),
            },
            "transformer": {"loaded": False, "version": None, "n_supported_tags": 0},
        },
    }


def test_health_is_unavailable_without_the_default_tagger(
    client_without_taggers: TestClient,
) -> None:
    response = client_without_taggers.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "unavailable"
    assert body["taggers"]["linear"] == {"loaded": False, "version": None, "n_supported_tags": 0}


def test_a_tagger_fresh_from_training_reports_the_dev_version(linear_tagger: Tagger) -> None:
    client = TestClient(create_app({"linear": linear_tagger}))

    assert suggest(client, {"title": TITLE})["version"] == "dev"
    assert client.get("/health").json()["taggers"]["linear"]["version"] == "dev"


def test_the_default_tagger_is_unavailable_when_not_loaded(
    client_without_taggers: TestClient,
) -> None:
    suggest(client_without_taggers, {"title": TITLE}, expected_status=503)


def test_the_openapi_schema_documents_the_contract(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "StackOverflow Tag Suggestion API"
    assert schema["info"]["version"] == __version__
    assert schema["info"]["description"]
    assert {"/suggest", "/health"} <= set(schema["paths"])
    components = schema["components"]["schemas"]
    request = components["SuggestRequest"]
    assert request["examples"]
    assert request["properties"]["title"]["maxLength"] == MAX_TITLE_LENGTH
    assert request["properties"]["tagger"]["enum"] == list(TAGGER_KINDS)
    number = request["properties"]["score_cutoff"]["anyOf"][0]
    assert (number["minimum"], number["maximum"]) == (0, 1)
    examples = schema["paths"]["/suggest"]["post"]["requestBody"]["content"]["application/json"][
        "examples"
    ]
    asked = [example["value"] for example in examples.values()]
    assert {value.get("tagger") for value in asked} == set(TAGGER_KINDS)
    assert any("score_cutoff" in value for value in asked)
    for value in asked:
        SuggestRequest.model_validate(value)
    for name in ("SuggestRequest", "SuggestResponse", "SuggestionModel", "HealthResponse"):
        for field in components[name]["properties"].values():
            assert field.get("description"), (name, field)
    assert client.get("/docs").status_code == 200


def test_one_log_line_per_request_without_the_title_at_info_level(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    secret_title = "Unique words zanzibar quokka in a JSON title"
    with caplog.at_level(logging.INFO, logger="so_tagger.api"):
        body = suggest(client, {"title": secret_title})

    records = [r for r in caplog.records if r.name == "so_tagger.api"]
    assert len(records) == 1
    assert "zanzibar" not in records[0].getMessage()
    fields = json.loads(records[0].getMessage())
    assert fields["event"] == "suggest"
    assert fields["tagger"] == "linear"
    assert fields["title_length"] == len(secret_title)
    assert fields["score_cutoff"] == body["score_cutoff"]
    assert fields["score_cutoff_origin"] == "tuned"
    assert fields["n_suggestions"] == len(body["suggestions"])
    assert fields["latency_ms"] >= 0


def test_the_log_line_records_a_chosen_score_cutoff_and_the_number_of_suggestions(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="so_tagger.api"):
        suggest(client, {"title": TITLE, "score_cutoff": 0})
        suggest(client, {"title": TITLE, "score_cutoff": 1})

    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == "so_tagger.api"]
    assert [(line["score_cutoff"], line["score_cutoff_origin"]) for line in lines] == [
        (0.0, "chosen"),
        (1.0, "chosen"),
    ]
    assert [line["n_suggestions"] for line in lines] == [len(FIXTURE_SUPPORTED_TAGS), 0]


def test_a_registry_with_a_tagger_under_another_kind_is_refused(linear_tagger: Tagger) -> None:
    with pytest.raises(ValueError, match="is a 'linear' Tagger"):
        create_app({"transformer": linear_tagger})
    with pytest.raises(ValueError, match="Unknown Tagger kinds: bert"):
        create_app({"bert": linear_tagger})


def test_load_taggers_skips_a_missing_directory(linear_tagger: Tagger, tmp_path: Path) -> None:
    linear_tagger.save(tmp_path / "linear")

    taggers = load_taggers({"linear": tmp_path / "linear", "transformer": tmp_path / "missing"})

    assert set(taggers) == {"linear"}
    assert taggers["linear"].supported_tags == FIXTURE_SUPPORTED_TAGS


def test_load_taggers_refuses_a_directory_of_another_kind(
    linear_tagger: Tagger, tmp_path: Path
) -> None:
    linear_tagger.save(tmp_path / "linear")

    with pytest.raises(TaggerError, match="not a 'transformer' one"):
        load_taggers({"transformer": tmp_path / "linear"})


def test_serve_loads_the_tagger_directory_from_the_environment(
    released_linear_tagger: Tagger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    released_linear_tagger.save(tmp_path / "linear")
    served: dict[str, Any] = {}

    def fake_run(app: FastAPI, host: str, port: int) -> None:
        served.update(app=app, host=host, port=port)

    monkeypatch.setattr("so_tagger.cli.uvicorn.run", fake_run)
    result = CliRunner().invoke(
        cli_app,
        ["serve", "--port", "9000"],
        env={"SO_TAGGER_LINEAR_DIR": str(tmp_path / "linear")},
    )

    assert result.exit_code == 0, result.output
    assert (served["host"], served["port"]) == ("127.0.0.1", 9000)
    health = TestClient(served["app"]).get("/health").json()
    assert health["taggers"]["linear"]["loaded"] is True
    assert health["taggers"]["linear"]["version"] == RELEASE_TAG


def test_serve_loads_both_taggers_and_sets_the_torch_threads_from_the_environment(
    released_linear_tagger: Tagger,
    released_transformer_tagger: Tagger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    released_linear_tagger.save(tmp_path / "linear")
    released_transformer_tagger.save(tmp_path / "transformer")
    served: dict[str, Any] = {}
    monkeypatch.setattr("so_tagger.cli.uvicorn.run", lambda app, host, port: served.update(app=app))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: served.update(threads=n))

    result = CliRunner().invoke(
        cli_app,
        ["serve"],
        env={
            "SO_TAGGER_LINEAR_DIR": str(tmp_path / "linear"),
            "SO_TAGGER_TRANSFORMER_DIR": str(tmp_path / "transformer"),
            "SO_TAGGER_TORCH_THREADS": "3",
        },
    )

    assert result.exit_code == 0, result.output
    assert served["threads"] == 3
    client = TestClient(served["app"])
    taggers = client.get("/health").json()["taggers"]
    assert taggers["linear"]["loaded"] and taggers["transformer"]["loaded"]
    assert suggest(client, {"title": TITLE, "tagger": "transformer"})["tagger"] == "transformer"


def test_serve_runs_the_linear_tagger_alone_without_pytorch_installed(
    released_linear_tagger: Tagger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The light image: no transformer extra, no Transformer tagger, the image's thread setting."""
    released_linear_tagger.save(tmp_path / "linear")
    for module in ("torch", "transformers"):
        monkeypatch.setitem(sys.modules, module, None)  # makes `import <module>` fail
    served: dict[str, Any] = {}
    monkeypatch.setattr("so_tagger.cli.uvicorn.run", lambda app, host, port: served.update(app=app))

    result = CliRunner().invoke(
        cli_app,
        ["serve"],
        env={
            "SO_TAGGER_LINEAR_DIR": str(tmp_path / "linear"),
            "SO_TAGGER_TRANSFORMER_DIR": str(tmp_path / "transformer"),
            "SO_TAGGER_TORCH_THREADS": "2",
        },
    )

    assert result.exit_code == 0, result.output
    client = TestClient(served["app"])
    health = client.get("/health")
    assert health.status_code == 200
    taggers = health.json()["taggers"]
    assert taggers["linear"]["loaded"] is True
    assert taggers["transformer"]["loaded"] is False
    assert suggest(client, {"title": TITLE, "tagger": "linear"})["tagger"] == "linear"
    suggest(client, {"title": TITLE, "tagger": "transformer"}, expected_status=503)


def test_serve_starts_without_a_tagger_and_reports_it_unhealthy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    served: dict[str, Any] = {}
    monkeypatch.setattr("so_tagger.cli.uvicorn.run", lambda app, host, port: served.update(app=app))

    result = CliRunner().invoke(
        cli_app,
        [
            "serve",
            "--linear-dir",
            str(tmp_path / "none"),
            "--transformer-dir",
            str(tmp_path / "none"),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "No linear Tagger" in result.output
    assert TestClient(served["app"]).get("/health").status_code == 503
