"""Test the Responses API contract and persistence."""

import base64
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
import yaml
from data.plugins.astrbot_plugin_openai_image_generation.src.generate import (
    ImageGenerationError,
)

ARGUMENTS = {"prompt": "cat", "description": "A cat"}


@pytest.mark.parametrize(
    "options",
    [
        {"description": None},
        {"number_of_images": 1},
        {"previous_response_id": "resp previous"},
        {"web_search": "false"},
    ],
)
def test_responses_rejects_unsupported_arguments(responses_api, options):
    with pytest.raises(ImageGenerationError, match="Invalid image arguments"):
        responses_api.prepare({**ARGUMENTS, **options})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings,expected_types",
    [
        ({}, ["image_generation", "web_search"]),
        ({"web_search": False}, ["image_generation"]),
    ],
)
async def test_responses_search_setting_controls_available_tools(
    responses_api, tmp_path, webp, settings, expected_types, mock_http
):
    encoded = base64.b64encode(webp).decode()
    handler = Mock(
        return_value=httpx.Response(
            200, json={"output": [{"type": "image_generation_call", "result": encoded}]}
        )
    )
    mock_http(responses_api, handler)
    arguments = {**ARGUMENTS, **settings}
    payload, _ = responses_api.prepare(arguments)
    await responses_api.generate(payload, [], tmp_path, arguments)

    body = json.loads(handler.call_args.args[0].content)
    assert [tool["type"] for tool in body["tools"]] == expected_types
    assert body["tool_choice"] == ({"type": "image_generation"} if settings else "auto")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 404])
async def test_unavailable_previous_response_is_not_retried(
    responses_api, tmp_path, status, mock_http
):
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(status, json={"error": {"message": "Not found"}})

    mock_http(responses_api, respond)
    arguments = {**ARGUMENTS, "previous_response_id": "resp_expired"}
    payload, _ = responses_api.prepare(arguments)
    with pytest.raises(
        ImageGenerationError,
        match="Previous response may have expired.*Ask for permission before retry",
    ):
        await responses_api.generate(payload, [], tmp_path, arguments)
    assert len(requests) == 1
    assert requests[0]["previous_response_id"] == "resp_expired"
    archive = yaml.safe_load((tmp_path / "0" / "request.yaml").read_text())
    assert archive["request"] == arguments
    assert "response_id" not in archive
    assert not list(tmp_path.glob("*/*.webp"))


def test_response_id_archive_write_is_atomic(
    responses_api, tmp_path, webp, monkeypatch
):
    directory = responses_api.create_request(tmp_path / "out", ARGUMENTS)
    archive_path = directory / "request.yaml"
    original = archive_path.read_bytes()
    replace = Path.replace

    def fail_archive_publish(path, target):
        if path.name == "request.yaml":
            raise OSError("Archive update failed")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_archive_publish)
    with pytest.raises(OSError, match="Archive update failed"):
        responses_api.save_images(
            {
                "id": "resp_created",
                "output": [
                    {
                        "type": "image_generation_call",
                        "result": base64.b64encode(webp).decode(),
                    }
                ],
            },
            directory,
            1,
        )
    assert archive_path.read_bytes() == original
    assert {path.name for path in directory.iterdir()} == {
        "request.yaml",
        "0.webp",
    }


@pytest.mark.parametrize(
    "result",
    [
        {"output": [{"type": "message"}]},
        {"output": [{"type": "image_generation_call", "result": "broken"}]},
        {"status": "incomplete", "output": []},
    ],
)
def test_responses_failures_preserve_request(responses_api, tmp_path, result):
    directory = responses_api.create_request(tmp_path / "out", ARGUMENTS)
    original = (directory / "request.yaml").read_bytes()
    with pytest.raises(ImageGenerationError):
        responses_api.save_images({"id": "resp_failed", **result}, directory, 1)
    assert {path.name for path in directory.iterdir()} == {"request.yaml"}
    assert (directory / "request.yaml").read_bytes() == original


def test_response_text_collects_only_assistant_text(responses_api):
    result = {
        "output": [
            {
                "type": "reasoning",
                "content": [{"type": "output_text", "text": "private"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "output_text", "text": "input"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": " First image. "},
                    {"type": "output_text", "text": "  "},
                    {"type": "refusal", "refusal": "ignored"},
                ],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "Second image."},
                ],
            },
        ]
    }
    assert (
        responses_api.response_text(result)
        == "First image.\n\nignored\n\nSecond image."
    )


def test_incomplete_image_failure_includes_provider_details(responses_api):
    with pytest.raises(ImageGenerationError) as failure:
        responses_api.image_results(
            {
                "output": [
                    {
                        "type": "image_generation_call",
                        "status": "failed",
                        "error": {
                            "code": "service_unavailable",
                            "message": "Image backend unavailable",
                        },
                    }
                ]
            }
        )
    assert '"status": "failed"' in str(failure.value)
    assert "service_unavailable" in str(failure.value)
    assert "Image backend unavailable" in str(failure.value)
    assert "Ask for permission before retry" in str(failure.value)
