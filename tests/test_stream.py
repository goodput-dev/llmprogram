"""Exercise streaming with mocked completions and local tool callbacks."""

import importlib
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import pytest

from llmprogram.LLMProgram import LLMProgram, LLMProgramError

# The package re-exports the class under the module name, so patch via the module.
llmprogram_module = importlib.import_module("llmprogram.LLMProgram")


async def chunks(*items: SimpleNamespace) -> AsyncIterator[SimpleNamespace]:
    for item in items:
        yield item


def chunk(
    *calls: SimpleNamespace, text: str | None = None, finish: str | None = None
) -> SimpleNamespace:
    delta = SimpleNamespace(content=text, tool_calls=calls or None)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish)])


def part(index: int, args: str, identifier: str | None = None) -> SimpleNamespace:
    function = SimpleNamespace(name="lookup" if identifier else None, arguments=args)
    return SimpleNamespace(index=index, id=identifier, function=function)


@pytest.fixture
async def program(
    sample_program_yaml: Path, mock_openai_client: AsyncMock
) -> AsyncIterator[LLMProgram]:
    with patch.object(llmprogram_module, "AsyncOpenAI", return_value=mock_openai_client):
        async with LLMProgram(str(sample_program_yaml), enable_cache=False) as instance:
            yield instance


async def test_plain_content(program: LLMProgram) -> None:
    create = program.client.chat.completions.create
    create.return_value = chunks(chunk(text="hello"), chunk(text='{"result": 1}', finish="stop"))
    assert [event async for event in program.stream(text="test")] == [
        {"type": "content", "data": {"content": "hello"}},
        {"type": "content", "data": {"result": 1}},
    ]
    create.assert_awaited_once()
    assert create.await_args.kwargs["response_format"] == {"type": "json_object"}


async def test_split_arguments_and_follow_up(program: LLMProgram) -> None:
    lookup = AsyncMock(return_value={"value": 7})
    program.tools = [{"name": "lookup", "function": lookup}]
    create = program.client.chat.completions.create
    create.side_effect = [
        chunks(
            chunk(part(0, "", "a")),
            chunk(part(0, '{"key":')),
            chunk(part(0, '"x"}')),
            chunk(finish="tool_calls"),
        ),
        chunks(chunk(text="seven"), chunk(text="!", finish="stop")),
    ]
    assert [event async for event in program.stream(text="test")] == [
        {"type": "tool_result", "tool_name": "lookup", "result": {"value": 7}},
        {"type": "content", "data": {"content": "seven"}},
        {"type": "content", "data": {"content": "!"}},
    ]
    lookup.assert_awaited_once_with(key="x")
    first, second = (request.kwargs for request in create.await_args_list)
    json.dumps(first)
    assert first["tools"] == [{"type": "function", "function": {"name": "lookup"}}]
    assert not second.get("tools")
    assert first["stream"] and second["stream"]
    assert first["response_format"] == second["response_format"] == {"type": "json_object"}
    assert second["messages"] == first["messages"] + [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"key":"x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": '{"value": 7}'},
    ]


async def test_interleaved_calls(program: LLMProgram) -> None:
    lookup = AsyncMock(side_effect=[1, 2])
    program.tools = [{"name": "lookup", "function": lookup}]
    create = program.client.chat.completions.create
    create.side_effect = [
        chunks(
            chunk(part(0, '{"key":"', "a"), part(1, '{"key":"', "b")),
            chunk(part(1, 'y"}')),
            chunk(part(0, 'x"}'), finish="tool_calls"),
        ),
        chunks(chunk(text="done")),
    ]
    events = [event async for event in program.stream(text="test")]
    assert lookup.await_args_list == [call(key="x"), call(key="y")]
    assert [event["result"] for event in events[:-1]] == [1, 2]
    replies = create.await_args.kwargs["messages"][-2:]
    assert [(m["tool_call_id"], m["content"]) for m in replies] == [("a", "1"), ("b", "2")]


async def test_tool_error_reaches_model(program: LLMProgram) -> None:
    lookup = AsyncMock(side_effect=ValueError("unavailable"))
    program.tools = [{"name": "lookup", "function": lookup}]
    create = program.client.chat.completions.create
    create.side_effect = [
        chunks(chunk(part(0, "{}", "a")), chunk(finish="tool_calls")),
        chunks(chunk(text="fallback")),
    ]
    assert [event async for event in program.stream(text="test")] == [
        {"type": "tool_error", "tool_name": "lookup", "error": "unavailable"},
        {"type": "content", "data": {"content": "fallback"}},
    ]
    lookup.assert_awaited_once_with()
    assert create.await_args.kwargs["messages"][-1] == {
        "role": "tool",
        "tool_call_id": "a",
        "content": '{"error": "unavailable"}',
    }


@pytest.mark.parametrize("finish", [None, "length"])
async def test_unfinished_call_never_runs(program: LLMProgram, finish: str | None) -> None:
    lookup = AsyncMock(return_value=1)
    program.tools = [{"name": "lookup", "function": lookup}]
    create = program.client.chat.completions.create
    create.return_value = chunks(chunk(part(0, "{}", "a")), chunk(finish=finish))
    assert [event async for event in program.stream(text="test")] == []
    lookup.assert_not_awaited()
    create.assert_awaited_once()


async def test_missing_id_rejects_batch_before_execution(program: LLMProgram) -> None:
    lookup = AsyncMock(return_value=1)
    program.tools = [{"name": "lookup", "function": lookup}]
    incomplete = part(1, "{}", "b")
    incomplete.id = None
    create = program.client.chat.completions.create
    create.return_value = chunks(chunk(part(0, "{}", "a"), incomplete, finish="tool_calls"))
    with pytest.raises(LLMProgramError, match="missing an id"):
        async for _ in program.stream(text="test"):
            pytest.fail("Unexpected event for an incomplete batch")
    lookup.assert_not_awaited()
    create.assert_awaited_once()
