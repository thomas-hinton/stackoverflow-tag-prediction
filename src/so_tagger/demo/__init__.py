"""The Streamlit demo UI: a thin client of the HTTP API, never a Tagger of its own.

``client`` holds all the HTTP logic and is tested against the real API; ``page`` is the
Streamlit script that renders its results. Both need the `demo` extra (`uv sync --extra demo`).
"""
