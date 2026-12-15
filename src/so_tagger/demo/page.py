"""The Streamlit demo page: type a Title, pick a Tagger (or both), see the Suggestion lists.

Run by ``so-tagger demo``, never imported. It renders what ``so_tagger.demo.client`` returns
and holds no HTTP logic of its own; the API base URL comes from ``SO_TAGGER_API_URL``.
"""

import os

import httpx
import streamlit as st

from so_tagger.demo.client import (
    API_URL_ENV,
    DEFAULT_API_URL,
    ApiUnreachable,
    Health,
    InvalidTitle,
    SuggestionList,
    TaggerUnavailable,
    UnexpectedAnswer,
    api_client,
    check_health,
    suggest,
)

REPOSITORY_URL = "https://github.com/thomas-hinton/stackoverflow-tag-prediction"
REPORT_URL = f"{REPOSITORY_URL}/blob/main/docs/report.md"

EXAMPLES = (
    ("Clear", "How do I parse JSON in Python?"),
    ("Ambiguous", "Why does my loop never stop?"),
    ("Off-topic", "What is the best recipe for banana bread?"),
)
TAGGER_CHOICES = {
    "Linear": ("linear",),
    "Transformer": ("transformer",),
    "Both": ("linear", "transformer"),
}
TAGGER_LABELS = {"linear": "Linear tagger", "transformer": "Transformer tagger"}
# Below this top Score, the page says that no Supported tag clearly applies. (A bare string here
# would be rendered on the page by Streamlit's "magic".)
LOW_SCORE = 0.5


@st.cache_resource
def _cached_api_client(base_url: str) -> httpx.Client:
    return api_client(base_url)


def _use_example() -> None:
    title = st.session_state["example"]
    if title is not None:  # clicking the selected example again unselects it
        st.session_state["title"] = title
        st.session_state["asked"] = title


def _unreachable_message(error: ApiUnreachable) -> str:
    if error.timed_out:
        return (
            f"The API at {error.base_url} did not answer in time. A free hosted service may "
            "still be waking up: try again in a minute."
        )
    return (
        f"The API at {error.base_url} is unreachable. Start it with `docker compose up` or "
        "`so-tagger serve`, or wait a minute if it is waking up, then try again."
    )


def _unexpected_message(status_code: int) -> str:
    return f"The API answered with an unexpected status ({status_code}). Try again later."


def _not_available_message(tagger: str) -> str:
    return f"The {TAGGER_LABELS[tagger]} is not available on this deployment."


def _show_suggestions(result: SuggestionList) -> None:
    st.caption(f"Served version: `{result.version}`")
    for suggestion in result.suggestions:
        st.progress(suggestion.score, text=f"**{suggestion.tag}**: {suggestion.score:.0%}")
    if result.suggestions[0].score < LOW_SCORE:
        st.caption(
            "Every Score is low: no Supported tag clearly applies. The Title may be "
            "off-topic for StackOverflow."
        )


def _show_tagger(client: httpx.Client, health: Health, tagger: str, title: str) -> None:
    st.subheader(TAGGER_LABELS[tagger])
    if not health.loaded(tagger):
        st.info(_not_available_message(tagger))
        return
    match suggest(client, title, tagger):
        case SuggestionList() as result:
            _show_suggestions(result)
        case InvalidTitle(reason=reason):
            st.warning(f"This Title cannot be tagged. {reason}")
        case TaggerUnavailable():
            st.info(_not_available_message(tagger))
        case ApiUnreachable() as error:
            st.error(_unreachable_message(error))
        case UnexpectedAnswer(status_code=code):
            st.error(_unexpected_message(code))


def _show_results(client: httpx.Client, title: str, taggers: tuple[str, ...]) -> None:
    with st.spinner("Asking the API… If it was asleep, waking it up can take up to a minute."):
        health = check_health(client)
        match health:
            case ApiUnreachable() as error:
                st.error(_unreachable_message(error))
                return
            case UnexpectedAnswer(status_code=code):
                st.error(_unexpected_message(code))
                return
        for column, tagger in zip(st.columns(len(taggers)), taggers, strict=True):
            with column:
                _show_tagger(client, health, tagger, title)


def main() -> None:
    st.set_page_config(page_title="StackOverflow Tag Suggestions", page_icon="🏷️")
    client = _cached_api_client(os.environ.get(API_URL_ENV, DEFAULT_API_URL))

    st.title("StackOverflow Tag Suggestions")
    st.write(
        "Type the Title of a StackOverflow Question: each Tagger suggests up to five Tags, "
        "ranked by Score, the estimated probability that the Tag applies."
    )

    example_labels = {title: label for label, title in EXAMPLES}
    st.pills(
        "Try an example: a clear Title, an ambiguous one, an off-topic one",
        tuple(example_labels),
        key="example",
        format_func=lambda title: f"{example_labels[title]}: {title}",
        on_change=_use_example,
    )

    title = st.text_input("Title", key="title", placeholder=f"e.g. {EXAMPLES[0][1]}")
    choice = st.radio("Tagger", tuple(TAGGER_CHOICES), key="tagger", horizontal=True)
    if st.button("Suggest Tags", type="primary", key="submit"):
        st.session_state["asked"] = title

    asked = st.session_state.get("asked")
    if asked is not None:
        with st.container(key="results"):
            _show_results(client, asked, TAGGER_CHOICES[choice])

    st.divider()
    st.caption(
        "The **Linear tagger** (TF-IDF and logistic regression) is the assignment's machine "
        "learning model; the **Transformer tagger** (fine-tuned DistilBERT) is its deep "
        f"learning model. [Repository]({REPOSITORY_URL}) · [Comparison report]({REPORT_URL})"
    )


main()
