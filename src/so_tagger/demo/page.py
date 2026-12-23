"""The demo page, run by Streamlit (``so-tagger demo``).

A viewer types a Title, picks a Tagger (or both) and sees each Suggestion list with its Scores.
Every HTTP call goes through ``DemoApiClient``; this script only lays out its answers. What the
page says about each Tagger (its name, what it is, its version) comes from the API's catalogue;
the views and the example Titles are presentation.
"""

import os
from collections.abc import Mapping
from typing import Final

import streamlit as st

from so_tagger.demo import API_URL_ENV, DEFAULT_API_URL
from so_tagger.demo.client import (
    Answer,
    ApiUnreachable,
    Catalogue,
    DemoApiClient,
    InvalidTitle,
    TaggerNotAvailable,
    TaggerSuggestions,
)

REPOSITORY_URL: Final = "https://github.com/thomas-hinton/stackoverflow-tag-prediction"
REPORT_URL: Final = f"{REPOSITORY_URL}/blob/main/docs/report.md"

CHOICES: Final = {
    "Linear": ("linear",),
    "Transformer": ("transformer",),
    "Both": ("linear", "transformer"),
}

EXAMPLES: Final = {
    "How do I parse JSON in Python?": "clear",
    "Why is my program slow?": "ambiguous",
    "What is the best recipe for chocolate cake?": "off-topic",
}
"""Example Titles from the comparison report's qualitative comparison, with what they show."""

LOW_SCORE: Final = 0.5
"""Below this best Score, the page notes that no Tag looks likely for the Title."""

WAKING_UP: Final = "Asking the API... A free hosted API may take up to a minute to wake up."


@st.cache_resource
def _client(api_url: str) -> DemoApiClient:
    return DemoApiClient.connect(api_url)


def _use_example(title: str) -> None:
    st.session_state.title = title
    st.session_state.ask = True


def _ask() -> None:
    st.session_state.ask = True


def _ask_again() -> None:
    """Asks the new Tagger choice for the current Title; asks nothing before the first question."""
    if "answers" in st.session_state:
        _ask()


def _tagger_name(tagger: str, catalogue: Catalogue | ApiUnreachable) -> str:
    """The catalogue's name for ``tagger``, or its kind while the API cannot be reached."""
    return catalogue.name(tagger) if isinstance(catalogue, Catalogue) else tagger


def _show_answer(tagger: str, answer: Answer, catalogue: Catalogue | ApiUnreachable) -> None:
    name = _tagger_name(tagger, catalogue)
    st.subheader(name)
    match answer:
        case TaggerSuggestions(version=version, suggestions=suggestions):
            st.caption(f"Version `{version}`, Suggestions ranked by Score")
            for suggestion in suggestions:
                st.progress(suggestion.score, text=f"**{suggestion.tag}** · {suggestion.score:.0%}")
            if not suggestions:
                st.caption(
                    "No Tag reaches the Tagger's Tuned cut-off: this Title may be ambiguous or "
                    "off-topic."
                )
            elif suggestions[0].score < LOW_SCORE:
                st.caption(
                    "Low Scores: no Tag looks likely for this Title, which may be ambiguous or "
                    "off-topic."
                )
        case TaggerNotAvailable():
            st.info(f"The {name} is not available on this deployment.", icon="ℹ️")
        case ApiUnreachable(reason=reason):
            st.error(
                "No usable answer from the API right now. If it is hosted on a free service it "
                f"may be waking up: try again in a minute.\n\nDetails: {reason}",
                icon="🔌",
            )


def _show_answers(answers: Mapping[str, Answer], catalogue: Catalogue | ApiUnreachable) -> None:
    with st.container(key="answers"):
        invalid = next((a for a in answers.values() if isinstance(a, InvalidTitle)), None)
        if invalid is not None:  # the same reason for every Tagger: say it once
            st.warning(invalid.reason, icon="✏️")
            return
        columns = st.columns(len(answers), gap="large")
        for column, (tagger, answer) in zip(columns, answers.items(), strict=True):
            with column:
                _show_answer(tagger, answer, catalogue)


def _show_status(catalogue: Catalogue | ApiUnreachable, api_url: str) -> None:
    if isinstance(catalogue, ApiUnreachable):
        st.error(
            f"The API at `{api_url}` cannot be reached: it may be stopped, or waking up. "
            "Suggestions will be retried when you ask.",
            icon="🔌",
        )
        return
    served = [
        f"{t.name} `{t.version}`" if t.version else f"{t.name}: not available"
        for t in catalogue.taggers
    ]
    st.caption(f"API `{api_url}` · " + " · ".join(served))


def _footer(catalogue: Catalogue | ApiUnreachable) -> None:
    st.divider()
    about = (
        [f"**{t.name}**: {t.description}" for t in catalogue.taggers]
        if isinstance(catalogue, Catalogue)
        else []
    )
    links = f"[Repository]({REPOSITORY_URL}) · [Comparison report]({REPORT_URL})"
    st.caption("\n\n".join([*about, links]))


def main() -> None:
    st.set_page_config(page_title="StackOverflow Tag Suggestions", page_icon="🏷️")
    api_url = os.environ.get(API_URL_ENV, DEFAULT_API_URL)
    client = _client(api_url)

    st.title("StackOverflow Tag Suggestions")
    st.write("Type the Title of a StackOverflow Question: the Taggers suggest up to five Tags.")

    with st.spinner(WAKING_UP):
        catalogue = client.catalogue()
    _show_status(catalogue, api_url)

    st.text_input(
        "Title",
        key="title",
        max_chars=300,
        placeholder="e.g. How do I parse JSON in Python?",
        on_change=_ask,
    )
    choice = st.radio("Tagger", list(CHOICES), horizontal=True, key="tagger", on_change=_ask_again)
    st.button("Suggest Tags", type="primary", on_click=_ask)

    st.caption("Or try an example:")
    for title, kind in EXAMPLES.items():
        st.button(
            f"{title} · *{kind}*", key=f"example-{kind}", on_click=_use_example, args=(title,)
        )

    if st.session_state.pop("ask", False):
        title = st.session_state.get("title", "")
        known = catalogue if isinstance(catalogue, Catalogue) else None
        with st.spinner(WAKING_UP):
            st.session_state.answers = client.suggest(title, CHOICES[choice], known)
    if "answers" in st.session_state:
        _show_answers(st.session_state.answers, catalogue)

    _footer(catalogue)


main()
