"""Verify API preferences and shared cross-API accounting."""

from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("quota_scope", ["per_user", "total"])
async def test_both_apis_share_quota(service, tool_context, quota_scope, finish_turn):
    service.api.config[f"{quota_scope}_max_images"] = 1
    for api in service.apis.values():
        api.generate = AsyncMock(return_value=[])
    tools = {
        tool.api_name: tool
        for tool in service.context.add_llm_tools.call_args.args
        if hasattr(tool, "api_name")
    }
    arguments = {"prompt": "cat", "description": "A cat"}
    result = await tools["responses"].call(tool_context, **arguments)
    assert "Request sent successfully" in result
    result = await tools["image"].call(tool_context, **arguments)
    assert "1/1 images used" in result
    await finish_turn()
    service.apis["image"].generate.assert_not_awaited()
