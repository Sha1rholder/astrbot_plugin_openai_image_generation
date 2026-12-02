"""Test the plugin entry point, tool calls, message handling, and image delivery."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock, Mock, create_autospec

import httpx
import pytest
import yaml
from astrbot.api.message_components import Image
from astrbot.api.provider import ProviderRequest
from astrbot.core.astr_agent_runtime.tool_executor import FunctionToolExecutor
from astrbot.core.star.context import _resolve_tool_handler_module_path
from data.plugins.astrbot_plugin_openai_image_generation import main as plugin_module
from data.plugins.astrbot_plugin_openai_image_generation.src import (
    responses_api as responses_module,
)
from mcp.types import TextContent

ARGUMENTS = {"prompt": "cat", "description": "A cat"}


def test_registered_tools_have_plugin_ownership(service):
    tools = service.context.add_llm_tools.call_args.args
    assert all(
        _resolve_tool_handler_module_path(tool) == plugin_module.__name__
        for tool in tools
    )


@pytest.mark.asyncio
async def test_responses_continuation_from_archive_after_backend_restart(
    service, webp, finish_turn, mock_http, tool_context
):
    requests = []
    encoded = base64.b64encode(webp).decode()

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(requests)}",
                "output": [{"type": "image_generation_call", "result": encoded}],
            },
        )

    tool = service.context.add_llm_tools.call_args.args[1]
    mock_http(service.api, respond)
    await tool.call(tool_context, **ARGUMENTS)
    await finish_turn()
    archive = yaml.safe_load((service.output_dir / "0/request.yaml").read_text())
    assert archive["response_id"] == "resp_1"

    await service.api.close()
    service.apis["responses"] = responses_module.ResponsesAPI(
        service.api.config, service.api.plugin_dir
    )
    mock_http(service.api, respond)
    await tool.call(
        tool_context, **ARGUMENTS, previous_response_id=archive["response_id"]
    )
    await finish_turn()
    await tool.call(tool_context, **ARGUMENTS)
    await finish_turn()

    assert [body.get("previous_response_id") for body in requests] == [
        None,
        "resp_1",
        None,
    ]


@pytest.mark.asyncio
async def test_generation_rechecks_key_after_help(service, event):
    service.instructions(event)
    service.api.config["api_key"] = ""
    service.api.generate = AsyncMock()

    result = await service.generate(event, ARGUMENTS)
    assert "no usable OPENAI_API_KEY" in result
    service.api.generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("api_name", ["image", "responses"])
async def test_astrbot_executor_to_http_to_delivery(
    service, event, finish_turn, api_name, mock_http, image_bytes, tool_context
):
    outputs = [image_bytes(color="blue"), image_bytes(color="red")]
    encoded = [base64.b64encode(raw).decode() for raw in outputs]
    if api_name == "image":
        response = {"data": [{"b64_json": item} for item in encoded]}
        options = {"number_of_images": 3}
    else:
        response = {
            "output": [
                {"type": "image_generation_call", "result": item} for item in encoded
            ]
        }
        options = {}

    mock_http(service.apis[api_name], lambda _: httpx.Response(200, json=response))
    event.chain_result.side_effect = lambda parts: (
        plugin_module.AstrMessageEvent.chain_result(event, parts)
    )
    tool = next(
        tool
        for tool in service.context.add_llm_tools.call_args.args
        if getattr(tool, "api_name", None) == api_name
    )
    [result] = [
        item
        async for item in FunctionToolExecutor._execute_local(
            tool,
            tool_context,
            prompt=ARGUMENTS["prompt"],
            description=ARGUMENTS["description"],
            **options,
        )
    ]
    assert result is not None
    [content] = result.content
    assert (
        isinstance(content, TextContent) and "Request sent successfully" in content.text
    )
    await finish_turn()

    sender = service.context.send_message
    sender.assert_awaited_once()
    origin, message = sender.call_args.args
    assert origin == event.unified_msg_origin
    description, *images = message.chain
    assert description.text == ARGUMENTS["description"]
    paths = [service.output_dir / "0" / f"{i}.webp" for i in range(len(outputs))]
    assert [image.file for image in images] == [
        Image.fromFileSystem(str(path)).file for path in paths
    ]
    assert [path.read_bytes() for path in paths] == outputs


@pytest.mark.asyncio
async def test_retention_waits_for_delivery(
    service, event, monkeypatch, finish_turn, mock_http, webp
):
    """A second request must not prune files still being delivered by the first."""
    entered = asyncio.Event()
    release = asyncio.Event()
    original_send = service.context.send_message

    async def slow_send(origin, result):
        entered.set()
        await release.wait()
        return await original_send(origin, result)

    service.context.send_message = slow_send
    encoded = base64.b64encode(webp).decode()
    mock_http(
        service.api,
        lambda _: httpx.Response(
            200,
            json={"output": [{"type": "image_generation_call", "result": encoded}]},
        ),
    )
    arguments = ARGUMENTS
    await service.generate(event, arguments)
    try:
        await service.mark_agent_finished(event)
        await service.release_image_results(event)
        await asyncio.wait_for(entered.wait(), timeout=5)
        archive_size = (service.output_dir / "0" / "request.yaml").stat().st_size
        monkeypatch.setattr(service.api, "storage_limit", lambda: archive_size + 1)
        result = await service.generate(event, arguments)
        assert "No API request was made" in result
        assert (service.output_dir / "0" / "0.webp").is_file()
        assert (service.output_dir / "1" / "request.yaml").is_file()
        assert not (service.output_dir / "1" / "0.webp").exists()
        release.set()
        await finish_turn()
        result = await service.generate(event, arguments)
        assert "Request sent successfully" in result
        await finish_turn()
        assert not (service.output_dir / "0").exists()
        assert (service.output_dir / "2" / "0.webp").is_file()
    finally:
        release.set()


@pytest.mark.asyncio
async def test_terminate_cancels_running_and_queued_jobs_before_closing(
    plugin, service, event
):
    """Unloading cancels both active and queued work before closing the HTTP client."""
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def slow_generate(*_args, **_kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def close():
        assert cancelled.is_set()

    service.api.generate = AsyncMock(side_effect=slow_generate)
    service.api.close = AsyncMock(side_effect=close)
    first = asyncio.create_task(service.generate(event, ARGUMENTS))
    await asyncio.wait_for(entered.wait(), timeout=1)
    queued = asyncio.Event()
    run = service._run_generation

    async def run_second(*args):
        queued.set()
        await run(*args)

    service._run_generation = run_second
    second = asyncio.create_task(service.generate(event, ARGUMENTS))
    await asyncio.wait_for(queued.wait(), 1)
    await asyncio.wait_for(plugin.terminate(), timeout=1)
    service.api.generate.assert_awaited_once()
    service.api.close.assert_awaited_once()
    service.context.send_message.assert_not_awaited()
    assert "shutting down" in await service.generate(event, ARGUMENTS)
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert all(isinstance(result, asyncio.CancelledError) for result in results)


@pytest.mark.asyncio
async def test_invalid_arguments_do_not_create_a_quota_receipt(service, event):
    result = await service.generate(event, {"prompt": "", "description": "A cat"})
    assert "Invalid image arguments" in result
    assert not service.requests_dir.exists()


@pytest.mark.asyncio
async def test_archive_failure_does_not_enqueue(service, event, monkeypatch):
    """The tool must not acknowledge a queued job when its request cannot be saved."""
    monkeypatch.setattr(
        service.api, "create_request", Mock(side_effect=OSError("private path"))
    )
    service.api.generate = AsyncMock()
    result = await service.generate(event, ARGUMENTS)
    assert "No image generation task was queued" in result
    assert "private path" not in result
    service.api.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_quota_handles_sender_ids_containing_path_separators(
    service, event, finish_turn
):
    service.api.config["per_user_max_images"] = 1
    user_id = "../../someone/用户"
    event.get_sender_id.return_value = user_id
    service.api.generate = AsyncMock(return_value=[])
    assert "Request sent successfully" in await service.generate(event, ARGUMENTS)
    await finish_turn()

    archive = yaml.safe_load((service.output_dir / "0/request.yaml").read_text())
    assert archive["user_id"] == user_id
    assert len(list(service.requests_dir.glob("*.log"))) == 2
    assert "limit exceeded" in await service.generate(event, ARGUMENTS)


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", ["webchat", "qq_official"])
async def test_ready_results_wait_for_final_reply(plugin, service, event, platform):
    event.get_platform_name.return_value = platform
    service.api.generate = AsyncMock(return_value=[])
    ready = asyncio.Event()
    generate = service._generate

    async def prepare(*args):
        result = await generate(*args)
        ready.set()
        return result

    service._generate = prepare
    sender = event.send if platform == "qq_official" else service.context.send_message
    await service.generate(event, ARGUMENTS)
    await asyncio.wait_for(ready.wait(), 1)

    await plugin.release_image_results(event)
    await asyncio.sleep(0)
    sender.assert_not_awaited()
    await plugin.mark_agent_finished(event, Mock(), Mock())
    await asyncio.sleep(0)
    sender.assert_not_awaited()

    other = create_autospec(plugin_module.AstrMessageEvent, instance=True)
    other.unified_msg_origin = event.unified_msg_origin
    await plugin.mark_agent_finished(other, Mock(), Mock())
    await plugin.release_image_results(other)
    await asyncio.sleep(0)
    sender.assert_not_awaited()

    await plugin.release_image_results(event)
    await asyncio.wait_for(asyncio.gather(*service._tasks), 1)
    sender.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_pipeline_completion_releases_without_final_message(
    plugin, service, event, cancelled
):
    """Empty or interrupted turns can finish without a message-sent hook."""
    queued = asyncio.Event()
    finish = asyncio.Event()
    service.api.generate = AsyncMock(return_value=[])

    async def pipeline():
        await plugin.track_turn_completion(event, ProviderRequest())
        assert "Request sent successfully" in await service.generate(
            event,
            ARGUMENTS,
        )
        queued.set()
        await finish.wait()

    owner = asyncio.create_task(pipeline())
    await asyncio.wait_for(queued.wait(), 1)
    service.context.send_message.assert_not_awaited()
    if cancelled:
        owner.cancel()
    else:
        finish.set()
    await asyncio.gather(owner, return_exceptions=True)
    await asyncio.wait_for(asyncio.gather(*service._tasks), 1)
    service.context.send_message.assert_awaited_once()


@pytest.mark.asyncio
async def test_unload_cancels_result_waiting_for_reply(plugin, service, event):
    service.api.generate = AsyncMock(return_value=[])
    assert "Request sent successfully" in await service.generate(
        event,
        ARGUMENTS,
    )
    await asyncio.sleep(0)
    await asyncio.wait_for(plugin.terminate(), 1)
    service.context.send_message.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("image_result", [None, "invalid"])
async def test_responses_text_reaches_originating_agent_without_an_image(
    service, event, finish_turn, image_result, mock_http
):
    internal = "Backend explanation for the agent"
    output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": internal}],
        }
    ]
    if image_result is not None:
        output.append({"type": "image_generation_call", "result": image_result})
    mock_http(service.api, lambda _: httpx.Response(200, json={"output": output}))

    result = await service.generate(
        event, ARGUMENTS, agent_session_id="original-session"
    )
    assert "Request sent successfully" in result
    await finish_turn()

    service.context.send_message.assert_not_awaited()
    service.context.agent.run_turn.assert_awaited_once()
    feedback = service.context.agent.run_turn.call_args.kwargs
    assert feedback["session_id"] == "original-session"
    assert feedback["source_event"] is event
    assert internal in feedback["input_message"][0].text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["image_delivery", "feedback_submission", "feedback_execution"]
)
async def test_image_delivery_and_agent_feedback_fail_independently(
    service, event, tmp_path, finish_turn, failure
):
    """Never fall back to sending raw backend text or regenerating images."""

    async def generate(*args, on_request_sent, on_response_text, **kwargs):
        on_request_sent()
        on_response_text("Private backend response")
        return [tmp_path / "image.webp"]

    service.api.generate = AsyncMock(side_effect=generate)
    if failure == "image_delivery":
        service.context.send_message.side_effect = RuntimeError("Delivery failed")
    elif failure == "feedback_submission":
        service.context.agent.run_turn.side_effect = RuntimeError("Agent unavailable")
    else:
        service.context.agent.run_turn.return_value.result.side_effect = RuntimeError(
            "Agent failed"
        )
    await service.generate(event, ARGUMENTS)
    await finish_turn()
    service.context.send_message.assert_awaited_once()
    service.context.agent.run_turn.assert_awaited_once()
    assert "Private backend response" not in str(service.context.send_message.call_args)
    if failure == "image_delivery":
        assert (
            "unconfirmed"
            in service.context.agent.run_turn.call_args.kwargs["input_message"][0].text
        )
    service.api.generate.assert_awaited_once()


@pytest.mark.asyncio
async def test_unload_cancels_pending_feedback_agent(service, event, tmp_path):
    """Unloading owns the private follow-up turn as well as the HTTP work."""
    entered = asyncio.Event()

    async def generate(*args, on_request_sent, on_response_text, **kwargs):
        on_request_sent()
        on_response_text("Private backend response")
        return [tmp_path / "image.webp"]

    async def wait_for_agent():
        entered.set()
        await asyncio.Event().wait()

    service.api.generate = AsyncMock(side_effect=generate)
    service.context.agent.run_turn.return_value.result.side_effect = wait_for_agent
    await service.generate(event, ARGUMENTS)
    await service.mark_agent_finished(event)
    await service.release_image_results(event)
    await asyncio.wait_for(entered.wait(), 1)
    await asyncio.wait_for(service.terminate(), 1)
    service.context.agent.run_turn.return_value.cancel.assert_awaited_once()


def test_documented_json_examples_match_tool_schemas(service):
    import re

    examples = re.findall(r"```json\n(.*?)\n```", service.instructions_tool.guide, re.S)
    assert examples
    for example in examples:
        arguments = json.loads(example)
        for api in service.apis.values():
            if api.api_name == "image" and "previous_response_id" in arguments:
                continue
            if api.api_name == "responses" and "number_of_images" in arguments:
                continue
            api.prepare(arguments)
