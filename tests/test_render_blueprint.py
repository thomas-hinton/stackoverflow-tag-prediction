"""Seam 10: `render.yaml`, the Render Blueprint, read as Render reads it.

Render cannot be reached from the tests: they check the Blueprint against what the images
expect, read from their Dockerfiles (port, health endpoint), and against the image names and
tags the CD workflow publishes, so that a change on either side cannot silently break the
hosted demo.
"""

import re
from pathlib import Path
from typing import Any, NamedTuple

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

Service = dict[str, Any]


class ImageContract(NamedTuple):
    """What a Render service must agree on with the image it pulls."""

    service: str
    image: str
    dockerfile: str
    port_variable: str


API = ImageContract(
    service="so-tagger-api",
    image="ghcr.io/thomas-hinton/stackoverflow-tag-prediction:latest-linear",
    dockerfile="Dockerfile",
    port_variable="SO_TAGGER_PORT",
)
DEMO = ImageContract(
    service="so-tagger-demo",
    image="ghcr.io/thomas-hinton/stackoverflow-tag-prediction-demo:latest",
    dockerfile="Dockerfile.demo",
    port_variable="SO_TAGGER_DEMO_PORT",
)


@pytest.fixture(scope="module")
def services() -> dict[str, Service]:
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    return {service["name"]: service for service in blueprint["services"]}


def env(service: Service) -> dict[str, dict[str, Any]]:
    return {var["key"]: var for var in service.get("envVars", [])}


def test_it_declares_exactly_the_light_api_and_the_demo(services: dict[str, Service]) -> None:
    assert {name: service["image"]["url"] for name, service in services.items()} == {
        API.service: API.image,
        DEMO.service: DEMO.image,
    }


@pytest.mark.parametrize("contract", [API, DEMO], ids=lambda contract: contract.service)
def test_each_service_is_a_free_web_service_in_frankfurt_pulled_from_ghcr(
    services: dict[str, Service], contract: ImageContract
) -> None:
    service = services[contract.service]

    assert service["type"] == "web"
    assert service["runtime"] == "image"
    assert service["plan"] == "free"
    assert service["region"] == "frankfurt"
    assert "creds" not in service["image"]  # public GHCR packages: no secret


@pytest.mark.parametrize("contract", [API, DEMO], ids=lambda contract: contract.service)
def test_render_routes_to_the_port_and_health_endpoint_of_the_image(
    services: dict[str, Service], contract: ImageContract
) -> None:
    dockerfile = (ROOT / contract.dockerfile).read_text(encoding="utf-8")
    image_port = re.search(rf"{contract.port_variable}=(\d+)", dockerfile)
    assert image_port is not None
    service = services[contract.service]
    variables = env(service)

    assert variables["PORT"]["value"] == image_port.group(1)
    assert variables[contract.port_variable]["value"] == image_port.group(1)
    assert f"EXPOSE {image_port.group(1)}" in dockerfile
    assert f'}}{service["healthCheckPath"]}\\"' in dockerfile  # the image's HEALTHCHECK path


def test_the_demo_api_url_is_left_to_fill_in_at_creation(services: dict[str, Service]) -> None:
    api_url = env(services[DEMO.service])["SO_TAGGER_API_URL"]

    assert api_url == {"key": "SO_TAGGER_API_URL", "sync": False}
