"""Verify private-chat access across all registered image tools."""

from unittest.mock import AsyncMock

import pytest

NOTICE = "Non-admin users are currently only allowed to generate images in group chats."


@pytest.mark.asyncio
async def test_private_chat_denies_every_tool_before_other_checks(
    plugin, service, event, tool_context
):
    event.is_private_chat.return_value = True
    service.api.config["api_key"] = ""
    for tool in service.context.add_llm_tools.call_args.args:
        arguments = {} if tool.name.startswith("get_") else {"unsupported": True}
        assert await tool.call(tool_context, **arguments) == NOTICE

    assert [message async for message in plugin.image_help(event)] == [NOTICE]
    assert not service.requests_dir.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_private,is_admin", [(True, False), (False, True)])
async def test_private_chat_can_be_enabled_or_allowed_for_admin(
    service, event, finish_turn, allow_private, is_admin
):
    service.api.config["allow_non_admin_private_chat"] = allow_private
    event.is_private_chat.return_value = True
    event.is_admin.return_value = is_admin
    service.api.generate = AsyncMock(return_value=[])

    result = await service.generate(event, {"prompt": "cat", "description": "A cat"})
    assert "Request sent successfully" in result
    await finish_turn()
