"""Verify blocking admission ends at transmission, before generation completes."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from astrbot.api.message_components import Image

pytestmark = pytest.mark.asyncio

ARGUMENTS = {"prompt": "cat", "description": "A cat"}
SENT = "Request sent successfully"


async def test_tool_returns_before_http_response(service, event, finish_turn):
    received = asyncio.Event()
    respond = asyncio.Event()
    handled = asyncio.Event()

    async def handler(reader, writer):
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(
                int(line.split(b":", 1)[1])
                for line in headers.split(b"\r\n")
                if line.lower().startswith(b"content-length:")
            )
            await reader.readexactly(length)
            received.set()
            await respond.wait()
            body = b'{"error":"private upstream details"}'
            writer.write(
                f"HTTP/1.1 401 Unauthorized\r\nContent-Length: {len(body)}\r\n"
                "Content-Type: application/json\r\nConnection: close\r\n\r\n".encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()
            handled.set()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    service.api.client = httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}/v1/", trust_env=False
    )
    call = asyncio.create_task(service.generate(event, ARGUMENTS))
    try:
        await asyncio.wait_for(received.wait(), 3)
        assert SENT in await asyncio.wait_for(call, 3)
        respond.set()
        await finish_turn()

        service.context.send_message.assert_not_awaited()
        service.context.agent.run_turn.assert_awaited_once()
        feedback = service.context.agent.run_turn.call_args.kwargs["input_message"][
            0
        ].text
        assert "HTTP 401" in feedback
        assert "private upstream details" not in feedback
    finally:
        respond.set()
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)
        server.close()
        await server.wait_closed()
        if received.is_set():
            await asyncio.wait_for(handled.wait(), 3)


@pytest.mark.parametrize("proxy_connect", [True, False])
async def test_pre_submission_transport_failure_returns_to_model(
    service, event, proxy_connect, mock_http
):
    async def fail(request):
        if proxy_connect:
            trace = request.extensions["trace"]
            await trace(
                "http11.send_request_body.started",
                {"request": SimpleNamespace(method=b"CONNECT")},
            )
            await trace("http11.send_request_body.complete", {})
            raise httpx.ConnectError("private connection details")
        return httpx.Response(403)

    mock_http(service.api, fail)
    result = await service.generate(event, ARGUMENTS)
    assert ("connection failed" if proxy_connect else "HTTP 403") in result
    assert "private connection details" not in result
    service.context.agent.run_turn.assert_not_awaited()


async def test_invalid_reference_payload_returns_to_model(service, event, mock_http):
    """Readable attachments still need format validation before acknowledging submission."""
    event.get_messages.return_value = [Image.fromBase64("invalid-image")]
    requests = []

    def unexpected_request(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise AssertionError("Invalid references must not trigger an HTTP request")

    mock_http(service.api, unexpected_request)
    result = await service.generate(
        event, {"prompt": "cat", "reference_images": [0], "description": "A cat"}
    )
    assert "References must be valid" in result
    assert not requests
    service.context.send_message.assert_not_awaited()


@pytest.mark.parametrize("protocol", ["http11", "http2"])
async def test_body_started_does_not_release_tool_but_completed_does(
    service, event, protocol, finish_turn, mock_http
):
    """A partial upload must remain blocking for both supported HTTP protocols."""
    started = asyncio.Event()
    finish_upload = asyncio.Event()
    finish_response = asyncio.Event()

    async def transport(request):
        trace = request.extensions["trace"]
        await trace(
            f"{protocol}.send_request_body.started",
            {"request": SimpleNamespace(method=b"POST")},
        )
        started.set()
        await finish_upload.wait()
        await trace(f"{protocol}.send_request_body.complete", {})
        await finish_response.wait()
        raise httpx.ReadTimeout("private")

    mock_http(service.api, transport)
    call = asyncio.create_task(service.generate(event, ARGUMENTS))
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert not call.done()
        finish_upload.set()
        result = await asyncio.wait_for(call, 1)
        assert SENT in result
        service.context.send_message.assert_not_awaited()
        finish_response.set()
        await finish_turn()
        service.context.send_message.assert_not_awaited()
        service.context.agent.run_turn.assert_awaited_once()
        message = service.context.agent.run_turn.call_args.kwargs["input_message"][
            0
        ].text
        assert "timed out" in message
        assert "private" not in message
    finally:
        finish_upload.set()
        finish_response.set()
        call.cancel()
        await asyncio.gather(call, return_exceptions=True)


async def test_cancelling_tool_before_submission_cancels_pending_upload(
    service, event, mock_http
):
    """Timed out tool calls must not submit a request later in the background."""
    entered = asyncio.Event()
    cancelled = asyncio.Event()

    async def transport(request: httpx.Request) -> httpx.Response:
        entered.set()
        try:
            await asyncio.Event().wait()
            raise AssertionError("Pending upload unexpectedly resumed")
        finally:
            cancelled.set()

    mock_http(service.api, transport)
    call = asyncio.create_task(service.generate(event, ARGUMENTS))
    await asyncio.wait_for(entered.wait(), 1)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert cancelled.is_set()
    service.context.send_message.assert_not_awaited()
