"""Collecting Questions from the StackExchange API to grow the raw dataset (docs/adr/0006).

Collection walks back in time: it asks for StackOverflow Questions created before the oldest
Question already in the dataset, newest first, so that the Tag distribution stays close to the
current one. The window is derived from the dataset alone. StackOverflow post ids grow with
creation time, so the oldest Questions are those with the smallest post ids; one request reads
their creation dates. (A Question migrated from another site gets a new id but keeps its date:
such a Question may move the window less far back than it could, which only costs requests,
since post ids already in the dataset are never appended again.)

Switching to the most recent Questions only means changing ``collection_window_end`` and the
paging in ``collect_questions``; see docs/operations.md.
"""

import gzip
import html
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from so_tagger.config import CollectionConfig
from so_tagger.domain import Question

logger = logging.getLogger(__name__)

API_URL = "https://api.stackexchange.com/2.3"
SITE = "stackoverflow"
PAGE_SIZE = 100
QUESTION_FILTER = "!IrHxQVLFBCVDT"
"""Created with `/filters/create`: each Question's question_id, title, tags, score and
creation_date, plus the wrapper's items, has_more, backoff, quota and error fields. The score
selects the Questions and the creation date moves the window; only the id, the Title and the
Tags are written to the dataset."""
KEYLESS_QUOTA = 300
"""Requests a day the API allows an address that sends no key."""
REQUEST_TIMEOUT = 60
DATA_STATS_SCHEMA_VERSION = 1
"""Version of the data statistics file written by `collect --data-stats` (docs/metrics.md)."""


class CollectionError(ValueError):
    """Collection was refused or could not gather any Question."""


class StackExchangeError(Exception):
    """The StackExchange API answered with an error or could not be reached."""


class StackExchangeApi:
    """A minimal StackExchange API client that honours the API's `backoff` field."""

    def __init__(
        self,
        base_url: str = API_URL,
        key: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.sleep = sleep
        self.quota_remaining: int | None = None
        self._not_before = 0.0

    def get(self, path: str, params: dict[str, str | int]) -> dict[str, Any]:
        """Send a GET request, waiting first for any backoff the previous answer asked for."""
        query = {"site": SITE, "filter": QUESTION_FILTER, **params}
        if self.key:
            query["key"] = self.key
        url = f"{self.base_url}{path}?{urllib.parse.urlencode(query)}"
        wait = self._not_before - time.monotonic()
        if wait > 0:
            logger.info("The StackExchange API asked to back off: waiting %.0f s.", wait)
            self.sleep(wait)
        body = self._fetch(url)
        if "quota_remaining" in body:
            self.quota_remaining = int(body["quota_remaining"])
        if "backoff" in body:
            self._not_before = time.monotonic() + float(body["backoff"])
        if "error_id" in body:
            raise StackExchangeError(
                f"{body.get('error_name', 'error')} ({body['error_id']}): "
                f"{body.get('error_message', 'no message')}"
            )
        return body

    def _fetch(self, url: str) -> dict[str, Any]:
        request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                return _json_body(response.read(), response.headers.get("Content-Encoding"))
        except urllib.error.HTTPError as error:
            # Errors come back as a JSON wrapper with error_id, error_name and error_message.
            try:
                return _json_body(error.read(), error.headers.get("Content-Encoding"))
            except StackExchangeError:
                raise StackExchangeError(f"HTTP {error.code} from the StackExchange API") from error
        except (urllib.error.URLError, TimeoutError) as error:
            raise StackExchangeError(f"Cannot reach the StackExchange API: {error}") from error


def _json_body(payload: bytes, encoding: str | None) -> dict[str, Any]:
    try:
        if encoding == "gzip":
            payload = gzip.decompress(payload)
        body = json.loads(payload)
    except (EOFError, OSError, ValueError) as error:
        raise StackExchangeError(
            f"Unreadable answer from the StackExchange API: {error}"
        ) from error
    if not isinstance(body, dict):
        raise StackExchangeError("Unexpected answer from the StackExchange API: not an object.")
    return body


@dataclass(frozen=True, slots=True)
class CollectedQuestion:
    question: Question
    created: int
    """Creation date, in seconds since the epoch (UTC)."""


@dataclass(slots=True)
class Collection:
    """What one run of `collect` gathered."""

    requested: int
    window_end: int
    """Questions were requested created up to this date (seconds since the epoch, UTC)."""
    new: list[CollectedQuestion] = field(default_factory=list)
    """Questions to append: not in the dataset, at most ``requested`` of them."""
    already_known: int = 0
    """Questions returned with at least the minimum score that the dataset already holds."""
    stop_reason: str | None = None
    """Why collection stopped before reaching ``requested``."""
    quota_remaining: int | None = None

    @property
    def collected(self) -> int:
        """Questions returned with at least the minimum score, new or already in the dataset."""
        return len(self.new) + self.already_known

    def data_stats(self, raw_before: int, raw_after: int) -> dict[str, int]:
        """The data statistics file: the raw dataset's Questions around this collection."""
        return {
            "schema_version": DATA_STATS_SCHEMA_VERSION,
            "raw_questions_before": raw_before,
            "raw_questions_after": raw_after,
            "questions_requested": self.requested,
            "questions_collected": self.collected,
            "questions_appended": len(self.new),
        }

    def report(self) -> str:
        lines = [
            f"Asked for {self.requested} Questions: {self.collected} collected, "
            f"{len(self.new)} appended, {self.already_known} already in the dataset."
        ]
        if self.new:
            oldest = min(item.created for item in self.new)
            newest = max(item.created for item in self.new)
            lines.append(
                f"Window covered: Questions created from {_date(oldest)} to {_date(newest)} "
                f"(requested up to {_date(self.window_end)})."
            )
        else:
            lines.append(f"Window requested: Questions created up to {_date(self.window_end)}.")
        quota = "unknown" if self.quota_remaining is None else str(self.quota_remaining)
        lines.append(f"Remaining StackExchange quota: {quota} requests today.")
        return "\n".join(lines)


def _date(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def check_caps(requested: int, dataset_questions: int, settings: CollectionConfig) -> None:
    """Refuse a run above the per-run cap or one that would take the dataset above its cap."""
    if requested > settings.max_questions_per_run:
        raise CollectionError(
            f"Asked for {requested} Questions, above the per-run cap of "
            f"{settings.max_questions_per_run} (`max_questions_per_run` in [collection])."
        )
    if dataset_questions + requested > settings.max_dataset_questions:
        raise CollectionError(
            f"The dataset holds {dataset_questions} Questions: {requested} more would take it "
            f"above the cap of {settings.max_dataset_questions} Questions "
            "(`max_dataset_questions` in [collection]). The cap is reached: going further needs "
            "a new decision (fewer epochs, sampling or a GPU) so that the Transformer tagger "
            "still trains within GitHub's 6-hour job limit."
        )


def collection_window_end(api: StackExchangeApi, questions: Sequence[Question]) -> int:
    """The latest creation date to request: just before the oldest Question in the dataset.

    Reads the creation dates of the Questions with the smallest post ids, a batch of
    ``PAGE_SIZE`` in one request, so that a deleted oldest Question does not break the window.
    """
    if not questions:
        raise CollectionError("The raw dataset holds no Question to start the window from.")
    oldest_ids = sorted(question.id for question in questions)[:PAGE_SIZE]
    ids = ";".join(str(post_id) for post_id in oldest_ids)
    try:
        items = api.get(f"/questions/{ids}", {"pagesize": PAGE_SIZE}).get("items", [])
    except StackExchangeError as error:
        raise CollectionError(f"Could not read the oldest Question's date: {error}") from error
    if not items:
        raise CollectionError(
            f"None of the {len(oldest_ids)} oldest Questions of the dataset exist on StackOverflow "
            "any more: the collection window cannot be derived."
        )
    return min(int(item["creation_date"]) for item in items) - 1


def collect_questions(
    api: StackExchangeApi, questions: Sequence[Question], requested: int, min_score: int
) -> Collection:
    """Walk back in time from the dataset's oldest Question until ``requested`` new Questions
    with at least ``min_score`` are gathered, the API has no older Question, or it stops us."""
    known = {question.id for question in questions}
    collection = Collection(requested, collection_window_end(api, questions))
    seen: set[int] = set()
    to_date = collection.window_end
    while len(collection.new) < requested:
        try:
            page = api.get(
                "/questions",
                {
                    "sort": "creation",
                    "order": "desc",
                    "todate": to_date,
                    "pagesize": PAGE_SIZE,
                    "page": 1,
                },
            )
        except StackExchangeError as error:
            collection.stop_reason = str(error)
            break
        items = page.get("items", [])
        fresh = [item for item in items if int(item["question_id"]) not in seen]
        for item in fresh:
            question = _collected_question(item)
            seen.add(question.question.id)
            if int(item["score"]) < min_score:
                continue
            if question.question.id in known:
                collection.already_known += 1
            else:
                collection.new.append(question)
                if len(collection.new) == requested:
                    break
        if api.quota_remaining == 0:
            collection.stop_reason = "the daily StackExchange quota is exhausted"
            break
        if not items or not page.get("has_more", False):
            collection.stop_reason = "the API has no older Question"
            break
        # Page by moving the window rather than the page number: the next request ends at the
        # oldest creation date seen, which it may include again (duplicates are skipped), or
        # just before it when this page brought nothing new.
        oldest = min(int(item["creation_date"]) for item in items)
        to_date = oldest if fresh else oldest - 1
    collection.quota_remaining = api.quota_remaining
    return collection


def _collected_question(item: dict[str, Any]) -> CollectedQuestion:
    question = Question(
        id=int(item["question_id"]),
        title=html.unescape(item["title"]),
        tags=tuple(item["tags"]),
    )
    return CollectedQuestion(question, int(item["creation_date"]))
