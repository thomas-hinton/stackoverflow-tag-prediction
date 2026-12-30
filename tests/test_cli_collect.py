"""Seam 3: `so-tagger collect`, run against a local fake StackExchange API.

The fake server replays responses recorded from the real API (tests/fixtures/stackexchange/):
the batch request for the creation date of the oldest Question in the dataset, then two pages
of StackOverflow Questions created just before it, newest first. No test reaches the real API.
"""

import copy
import csv
import gzip
import json
import shutil
import socket
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from typer.testing import CliRunner, Result

from so_tagger.cli import app
from tests.conftest import FIXTURE_DATASET, FIXTURES

RECORDED = FIXTURES / "stackexchange"
OLDEST_CREATION_DATE = 1262304018  # creation date of post 1987528, recorded from the API

runner = CliRunner()


def recorded(name: str) -> dict[str, Any]:
    response: dict[str, Any] = json.loads((RECORDED / f"{name}.json").read_text(encoding="utf-8"))
    return response


PAGE_1 = recorded("questions-page-1")
PAGE_2 = recorded("questions-page-2")


@dataclass
class Request:
    path: str
    params: dict[str, str]
    at: float


@dataclass
class FakeStackExchange:
    """Answers `/questions/{ids}` with the recorded oldest Question and `/questions` with the
    queued pages, one per request; an empty, final page once the queue is empty."""

    url: str = ""
    pages: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)
    compress: bool = False
    """Gzip every response, as the real API does."""
    corrupt_after: int | None = None
    """Answer with a truncated gzip body once this many requests were answered."""

    def queue(self, *pages: dict[str, Any], status: int = 200) -> None:
        self.pages.extend((status, page) for page in pages)

    def listing_requests(self) -> list[Request]:
        return [request for request in self.requests if request.path.endswith("/questions")]

    def respond(self, path: str) -> tuple[int, dict[str, Any]]:
        if path.endswith("/questions"):
            if self.pages:
                return self.pages.pop(0)
            return 200, {"items": [], "has_more": False, "quota_max": 300, "quota_remaining": 250}
        return 200, recorded("oldest-question")


@pytest.fixture
def stackexchange() -> Iterator[FakeStackExchange]:
    fake = FakeStackExchange()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parts = urlsplit(self.path)
            params = {key: values[0] for key, values in parse_qs(parts.query).items()}
            fake.requests.append(Request(parts.path, params, time.monotonic()))
            status, body = fake.respond(parts.path)
            payload = json.dumps(body).encode()
            self.send_response(status)
            if fake.compress:
                payload = gzip.compress(payload)
                if fake.corrupt_after is not None and len(fake.requests) > fake.corrupt_after:
                    payload = payload[:10]
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    fake.url = f"http://127.0.0.1:{server.server_address[1]}/2.3"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    path = tmp_path / "stackoverflow_posts.csv"
    shutil.copyfile(FIXTURE_DATASET, path)
    return path


def collect(
    fake: FakeStackExchange, raw: Path, config: Path, *args: str, env: dict[str, str] | None = None
) -> Result:
    return runner.invoke(
        app,
        ["collect", "--raw", str(raw), "--config", str(config), "--api-url", fake.url, *args],
        env={"STACKEXCHANGE_KEY": "", **(env or {})},
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def new_rows(raw: Path) -> list[dict[str, str]]:
    existing = {row["post_id"] for row in read_rows(FIXTURE_DATASET)}
    return [row for row in read_rows(raw) if row["post_id"] not in existing]


def items_by_id(*pages: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {item["question_id"]: item for page in pages for item in page["items"]}


def test_collect_appends_questions_in_the_raw_format_that_prepare_and_split_read(
    tmp_path: Path, fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1, PAGE_2)

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    original = FIXTURE_DATASET.read_text(encoding="utf-8")
    assert raw.read_text(encoding="utf-8").startswith(original)
    rows = new_rows(raw)
    assert len({row["post_id"] for row in rows}) == 100
    # Post 1987524 is "Turn a number into star rating display using jQuery and CSS", tagged
    # javascript, jquery, css, rating: known Tags keep the dataset's tag id, unknown ones get none.
    rating = [row for row in rows if row["post_id"] == "1987524"]
    assert [(r["tag_name"], r["tag_id"], r["tag_position"]) for r in rating] == [
        ("javascript", "3", "0"),
        ("jquery", "", "1"),
        ("css", "4", "2"),
        ("rating", "", "3"),
    ]
    # HTML entities in Titles are decoded.
    titles = {row["post_id"]: row["title"] for row in rows}
    assert titles["1987477"] == (
        "How to call C# method taking a parameter of type Expression<T> from F#?"
    )
    assert "Asked for 100 Questions" in result.output

    prepared, splits = tmp_path / "prepared", tmp_path / "splits"
    for command in (
        ["prepare", "--raw", str(raw), "--output-dir", str(prepared)],
        ["split", "--prepared-dir", str(prepared), "--output-dir", str(splits)],
    ):
        outcome = runner.invoke(app, [*command, "--config", str(fixture_config)])
        assert outcome.exit_code == 0, outcome.output


def test_collect_writes_the_data_statistics_of_the_collection(
    tmp_path: Path, fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    page = copy.deepcopy(PAGE_1)
    # The fixture dataset already holds post 1007: collected, but not appended.
    page["items"][0]["question_id"] = 1007
    stackexchange.queue(page, PAGE_2)
    before = len({row["post_id"] for row in read_rows(raw)})
    stats = tmp_path / "metrics" / "data-stats.json"

    result = collect(
        stackexchange, raw, fixture_config, "--count", "60", "--data-stats", str(stats)
    )

    assert result.exit_code == 0, result.output
    assert json.loads(stats.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "raw_questions_before": before,
        "raw_questions_after": before + 60,
        "questions_requested": 60,
        "questions_collected": 61,
        "questions_appended": 60,
    }
    assert len({row["post_id"] for row in read_rows(raw)}) == before + 60
    assert f"Data statistics written to {stats}" in result.output


def test_a_failed_collection_writes_no_data_statistics(
    tmp_path: Path, fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue({"items": [], "has_more": False, "quota_max": 300, "quota_remaining": 0})
    stats = tmp_path / "data-stats.json"

    result = collect(
        stackexchange, raw, fixture_config, "--count", "10", "--data-stats", str(stats)
    )

    assert result.exit_code == 1
    assert not stats.exists()


def test_questions_already_in_the_dataset_are_not_appended_twice(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    page = copy.deepcopy(PAGE_1)
    # The fixture dataset already holds post 1007; the API returns it again within the window.
    page["items"][0]["question_id"] = 1007
    stackexchange.queue(page, PAGE_2)
    before = read_rows(raw)

    first = collect(stackexchange, raw, fixture_config, "--count", "60")
    stackexchange.queue(page, PAGE_2)
    second = collect(stackexchange, raw, fixture_config, "--count", "60")

    assert first.exit_code == 0, first.output
    assert "61 collected, 60 appended, 1 already in the dataset" in first.output
    assert second.exit_code == 0, second.output
    rows = read_rows(raw)
    assert [row for row in rows if row["post_id"] == "1007"] == [
        row for row in before if row["post_id"] == "1007"
    ]
    pairs = [(row["post_id"], row["tag_name"]) for row in rows]
    assert len(pairs) == len(set(pairs))
    assert len({row["post_id"] for row in new_rows(raw)}) == 120


def test_the_window_ends_before_the_oldest_question_in_the_dataset(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1, PAGE_2)

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    # The oldest Questions of the dataset are looked up, smallest post ids first.
    lookup = stackexchange.requests[0]
    assert lookup.path.startswith("/2.3/questions/1007;1014;")
    listings = stackexchange.listing_requests()
    assert int(listings[0].params["todate"]) < OLDEST_CREATION_DATE
    assert all(int(request.params["todate"]) < OLDEST_CREATION_DATE for request in listings)
    # Walking back: each page ends no later than the previous one.
    ends = [int(request.params["todate"]) for request in listings]
    assert ends == sorted(ends, reverse=True)
    assert {r.params["sort"] for r in listings} == {"creation"}
    assert {r.params["site"] for r in listings} == {"stackoverflow"}
    assert {r.params["pagesize"] for r in listings} == {"100"}
    assert all(r.params["filter"] for r in stackexchange.requests)
    assert "Window covered: Questions created from 2009-12-31" in result.output


def test_questions_below_the_minimum_score_are_not_appended(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1, PAGE_2)

    result = collect(stackexchange, raw, fixture_config, "--count", "200")

    assert result.exit_code == 0, result.output
    items = items_by_id(PAGE_1, PAGE_2)
    appended = {int(row["post_id"]) for row in new_rows(raw)}
    # The two recorded pages hold 77 and 71 Questions scoring at least 1.
    assert appended == {post_id for post_id, item in items.items() if item["score"] >= 1}
    assert len(appended) == 148


def test_a_run_above_the_per_run_cap_is_refused_before_any_request(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    before = raw.read_bytes()

    # Per-run cap of the fixture configuration: 200.
    result = collect(stackexchange, raw, fixture_config, "--count", "201")

    assert result.exit_code == 1
    assert "above the per-run cap of 200" in result.output
    assert stackexchange.requests == []
    assert raw.read_bytes() == before


def test_a_run_that_would_exceed_the_total_cap_is_refused_before_any_request(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    # Grow the fixture dataset from 73 to 900 Questions: 200 more would exceed the total cap of
    # 1000 Questions of the fixture configuration.
    with raw.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        for n in range(900 - 73):
            writer.writerow((900_000 + n, "python", "16", 0, f"Filler Title {n}"))
    before = raw.read_bytes()

    result = collect(stackexchange, raw, fixture_config, "--count", "200")

    assert result.exit_code == 1
    assert "above the cap of 1000 Questions" in result.output
    assert "The cap is reached: going further needs a new decision" in result.output
    assert stackexchange.requests == []
    assert raw.read_bytes() == before


def test_check_only_accepts_a_run_within_the_caps_without_collecting(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    before = raw.read_bytes()

    result = collect(stackexchange, raw, fixture_config, "--check-only")

    assert result.exit_code == 0, result.output
    # The fixture dataset holds 73 Questions; the fixture configuration asks for 50 by default.
    assert "50 Questions can be collected: the dataset would hold up to 123" in result.output
    assert stackexchange.requests == []
    assert raw.read_bytes() == before


def test_check_only_refuses_a_run_above_a_cap(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    result = collect(stackexchange, raw, fixture_config, "--check-only", "--count", "201")

    assert result.exit_code == 1
    assert "above the per-run cap of 200" in result.output
    assert stackexchange.requests == []


def test_a_backoff_from_the_api_is_honoured_before_the_next_request(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    page = {**PAGE_1, "backoff": 1}
    stackexchange.queue(page, PAGE_2)

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    first, second = stackexchange.listing_requests()[:2]
    assert second.at - first.at >= 1


def test_an_exhausted_quota_stops_collection_with_a_partial_count(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue({**PAGE_1, "quota_remaining": 0}, PAGE_2)

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    assert len(stackexchange.listing_requests()) == 1
    assert len({row["post_id"] for row in new_rows(raw)}) == 77
    assert "77 appended" in result.output
    assert "Warning: collected 77 of the 100 Questions" in result.output
    assert "quota is exhausted" in result.output
    assert "Remaining StackExchange quota: 0" in result.output


def test_a_throttled_request_stops_collection_with_a_partial_count(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    throttled = {
        "error_id": 502,
        "error_name": "throttle_violation",
        "error_message": "too many requests from this IP, more requests available in 3600 seconds",
    }
    stackexchange.queue(PAGE_1)
    stackexchange.queue(throttled, status=400)

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    assert len({row["post_id"] for row in new_rows(raw)}) == 77
    assert "throttle_violation" in result.output


def test_collecting_no_question_fails_and_leaves_the_dataset_unchanged(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue({"items": [], "has_more": False, "quota_max": 300, "quota_remaining": 0})
    before = raw.read_bytes()

    result = collect(stackexchange, raw, fixture_config, "--count", "10")

    assert result.exit_code == 1
    assert "No new Question collected" in result.output
    assert "Window requested: Questions created up to 2010-01-01 00:00:17 UTC" in result.output
    assert raw.read_bytes() == before


def test_without_a_key_collection_works_and_warns(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1)

    result = collect(stackexchange, raw, fixture_config, "--count", "10")

    assert result.exit_code == 0, result.output
    assert "STACKEXCHANGE_KEY is not set" in result.output
    assert "about 300 requests a day" in result.output
    assert all("key" not in request.params for request in stackexchange.requests)


def test_with_a_key_the_key_is_sent_with_every_request(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1)

    result = collect(
        stackexchange, raw, fixture_config, "--count", "10", env={"STACKEXCHANGE_KEY": "abc123"}
    )

    assert result.exit_code == 0, result.output
    assert "is not set" not in result.output
    assert {request.params["key"] for request in stackexchange.requests} == {"abc123"}


def test_the_default_number_of_questions_comes_from_the_configuration(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1)

    result = collect(stackexchange, raw, fixture_config)

    assert result.exit_code == 0, result.output
    # `default_questions = 50` in the fixture configuration.
    assert "Asked for 50 Questions" in result.output
    assert len({row["post_id"] for row in new_rows(raw)}) == 50


def test_the_api_url_can_be_set_from_the_environment(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.queue(PAGE_1)

    result = runner.invoke(
        app,
        ["collect", "--raw", str(raw), "--config", str(fixture_config), "--count", "5"],
        env={"STACKEXCHANGE_API_URL": stackexchange.url, "STACKEXCHANGE_KEY": ""},
    )

    assert result.exit_code == 0, result.output
    assert stackexchange.requests


def test_gzip_compressed_responses_are_read(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.compress = True
    stackexchange.queue(PAGE_1)
    stackexchange.queue(
        {"error_id": 502, "error_name": "throttle_violation", "error_message": "slow down"},
        status=400,
    )

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    assert len({row["post_id"] for row in new_rows(raw)}) == 77
    assert "throttle_violation" in result.output


def test_an_unreachable_api_fails_clearly_and_leaves_the_dataset_unchanged(
    fixture_config: Path, raw: Path
) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    before = raw.read_bytes()

    result = runner.invoke(
        app,
        [
            "collect",
            "--raw",
            str(raw),
            "--config",
            str(fixture_config),
            "--count",
            "5",
            "--api-url",
            f"http://127.0.0.1:{closed_port}/2.3",
        ],
        env={"STACKEXCHANGE_KEY": ""},
    )

    assert result.exit_code == 1
    assert "Cannot reach the StackExchange API" in result.output
    assert raw.read_bytes() == before


def test_an_unreadable_answer_stops_collection_cleanly(
    fixture_config: Path, raw: Path, stackexchange: FakeStackExchange
) -> None:
    stackexchange.compress = True
    stackexchange.queue(PAGE_1, PAGE_2)
    stackexchange.corrupt_after = 2  # the third answer, PAGE_2, is cut short

    result = collect(stackexchange, raw, fixture_config, "--count", "100")

    assert result.exit_code == 0, result.output
    assert len({row["post_id"] for row in new_rows(raw)}) == 77
    assert "Unreadable answer from the StackExchange API" in result.output
