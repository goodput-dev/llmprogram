"""Configuration errors and optional OpenAI request parameters."""

from types import SimpleNamespace

import pytest
import yaml

from llmprogram import LLMProgram
from llmprogram.LLMProgram import LLMProgramError


@pytest.mark.parametrize(
    "field", ["model", "model.name", "system_prompt", "template", "input_schema", "output_schema"]
)
@pytest.mark.parametrize("value", ["missing", None])
def test_required_field(field, value, sample_program_config, tmp_path):
    config = sample_program_config
    parent = config["model"] if field == "model.name" else config
    key = field.split(".")[-1]
    if value == "missing":
        del parent[key]
    else:
        parent[key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(LLMProgramError) as exc:
        LLMProgram(str(path), enable_cache=False)
    assert str(path) in str(exc.value)
    assert f'"{field}"' in str(exc.value)


@pytest.mark.parametrize("contents", ["", "[]", "hello", "model: []"])
def test_invalid_config_mapping(contents, tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(contents)
    with pytest.raises(LLMProgramError) as exc:
        LLMProgram(str(path), enable_cache=False)
    assert str(path) in str(exc.value)


@pytest.mark.parametrize("model", [[], "local-model"])
def test_model_must_be_mapping(model, sample_program_config, tmp_path):
    sample_program_config["model"] = model
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(sample_program_config))
    with pytest.raises(LLMProgramError, match='field "model" must be a mapping'):
        LLMProgram(str(path), enable_cache=False)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("omitted", ["response_format", "temperature", "max_tokens", "all"])
async def test_optional_request_options(omitted, streaming, llm_program_with_mocks):
    program = llm_program_with_mocks
    fields = ("response_format", "temperature", "max_tokens")
    for field in fields if omitted == "all" else [omitted]:
        del program.config["model"][field]
    create = program.client.chat.completions.create
    if streaming:

        async def chunks():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content='{"result": "ok"}', tool_calls=None),
                        finish_reason="stop",
                    )
                ]
            )

        create.return_value = chunks()
        events = [event async for event in program.stream(text="test")]
        assert events
    else:
        result = await program(text="test")
        assert result["result"] == "processed text"
    sent = create.await_args.kwargs
    assert sent["model"] == program.config["model"]["name"]
    for field in fields:
        if field not in program.config["model"]:
            assert field not in sent
        else:
            expected = program.config["model"][field]
            if field == "response_format":
                expected = {"type": expected}
            assert sent[field] == expected


async def test_zero_temperature_is_sent(llm_program_with_mocks):
    program = llm_program_with_mocks
    program.config["model"]["temperature"] = 0
    await program(text="test")
    assert program.client.chat.completions.create.await_args.kwargs["temperature"] == 0
