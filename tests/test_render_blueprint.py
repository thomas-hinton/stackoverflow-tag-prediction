"""Seam 10: `render.yaml`, the Render Blueprint, read as Render reads it.

Render cannot be reached from the tests: they check the Blueprint against what the images
expect (port, health endpoint, image names and tags published by the CD workflow), so that a
change on either side cannot silently break the hosted demo.
"""

from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
API_IMAGE = "ghcr.io/thomas-hinton/stackoverflow-tag-prediction:latest-linear"
DEMO_IMAGE = "ghcr.io/thomas-hinton/stackoverflow-tag-prediction-demo:latest"


@pytest.fixture(scope="module")
def services() -> dict[str, dict[str, Any]]:
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    return {service["image"]["url"]: service for service in blueprint["services"]}


def env(service: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {var["key"]: var for var in service.get("envVars", [])}


def test_it_declares_exactly_the_light_api_and_the_demo(
    services: dict[str, dict[str, Any]],
) -> None:
    assert set(services) == {API_IMAGE, DEMO_IMAGE}


@pytest.mark.parametrize("image", [API_IMAGE, DEMO_IMAGE])
def test_each_service_is_a_free_web_service_in_frankfurt_pulled_from_ghcr(
    services: dict[str, dict[str, Any]], image: str
) -> None:
    service = services[image]

    assert service["type"] == "web"
    assert service["runtime"] == "image"
    assert service["plan"] == "free"
    assert service["region"] == "frankfurt"
    assert "creds" not in service["image"]  # public GHCR packages: no secret


@pytest.mark.parametrize(
    ("image", "port_variable", "port", "health_path"),
    [
        (API_IMAGE, "SO_TAGGER_PORT", "8000", "/health"),
        (DEMO_IMAGE, "SO_TAGGER_DEMO_PORT", "8501", "/_stcore/health"),
    ],
)
def test_render_routes_to_the_port_the_image_listens_on(
    services: dict[str, dict[str, Any]],
    image: str,
    port_variable: str,
    port: str,
    health_path: str,
) -> None:
    service = services[image]
    variables = env(service)

    assert variables["PORT"]["value"] == port
    assert variables[port_variable]["value"] == port
    assert service["healthCheckPath"] == health_path


def test_the_demo_api_url_is_left_to_fill_in_at_creation(
    services: dict[str, dict[str, Any]],
) -> None:
    api_url = env(services[DEMO_IMAGE])["SO_TAGGER_API_URL"]

    assert api_url == {"key": "SO_TAGGER_API_URL", "sync": False}
