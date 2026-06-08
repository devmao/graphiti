"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Running tests: pytest -xvs tests/llm_client/test_openai_generic_client.py

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import openai
import pytest
from pydantic import BaseModel

from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.prompts.models import Message


# ---------------------------------------------------------------------------
# Simple mock helper (tuple-return aware, for _generate_response tests)
# ---------------------------------------------------------------------------

def _make_simple_client(
    content: str, prompt_tokens: int = 10, completion_tokens: int = 5
) -> OpenAIGenericClient:
    """Return an OpenAIGenericClient whose underlying API call returns *content*.

    The mock response includes a usage object with token counts so that
    the tuple return (dict, input_tokens, output_tokens) is fully exercised.
    """
    choice = SimpleNamespace(
        message=SimpleNamespace(content=content),
        finish_reason='stop',
    )
    usage = SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    mock_response = SimpleNamespace(choices=[choice], usage=usage)

    mock_openai = AsyncMock()
    mock_openai.chat.completions.create = AsyncMock(return_value=mock_response)

    with patch('openai.AsyncOpenAI', return_value=mock_openai):
        client = OpenAIGenericClient(config=LLMConfig(api_key='test'))
        client.client = mock_openai
        return client


MESSAGES = [Message(role='user', content='hello')]


# ---------------------------------------------------------------------------
# Richer mock helpers (for generate_response / structured-output-mode tests)
# ---------------------------------------------------------------------------


class DummyChatCompletions:
    def __init__(self, content: str = '{}', error: Exception | None = None):
        self.create_calls: list[dict] = []
        self._content = content
        self._error = error

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        if self._error is not None:
            raise self._error
        message = SimpleNamespace(content=self._content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice], usage=None)


class DummyChat:
    def __init__(self, completions: DummyChatCompletions):
        self.completions = completions


class DummyClient:
    def __init__(self, completions: DummyChatCompletions):
        self.chat = DummyChat(completions)


class ResponseModel(BaseModel):
    foo: str


def _messages() -> list[Message]:
    return [
        Message(role='system', content='system message'),
        Message(role='user', content='user message'),
    ]


def _make_client(content: str = '{"foo": "bar"}', error: Exception | None = None, **kwargs):
    completions = DummyChatCompletions(content=content, error=error)
    client = OpenAIGenericClient(
        config=LLMConfig(api_key='test', model='test-model'),
        client=DummyClient(completions),
        **kwargs,
    )
    return client, completions


# ---------------------------------------------------------------------------
# Code-fence stripping tests  (_generate_response tuple-return path)
# ---------------------------------------------------------------------------

class TestCodeFenceStripping:
    """OpenAIGenericClient strips markdown code fences before JSON parsing.

    On the devmao fork, _generate_response returns tuple[dict, int, int]
    (parsed JSON, input_tokens, output_tokens).
    """

    @pytest.mark.asyncio
    async def test_plain_json_unchanged(self):
        client = _make_simple_client('{"key": "value"}')
        result, inp, out = await client._generate_response(MESSAGES)
        assert result == {'key': 'value'}
        assert inp == 10
        assert out == 5

    @pytest.mark.asyncio
    async def test_json_code_fence(self):
        client = _make_simple_client('```json\n{"key": "value"}\n```')
        result, _, _ = await client._generate_response(MESSAGES)
        assert result == {'key': 'value'}

    @pytest.mark.asyncio
    async def test_plain_code_fence(self):
        client = _make_simple_client('```\n{"key": "value"}\n```')
        result, _, _ = await client._generate_response(MESSAGES)
        assert result == {'key': 'value'}

    @pytest.mark.asyncio
    async def test_code_fence_with_extra_whitespace(self):
        client = _make_simple_client('```json\n  {"key": "value"}  \n```')
        result, _, _ = await client._generate_response(MESSAGES)
        assert result == {'key': 'value'}

    @pytest.mark.asyncio
    async def test_token_counts_returned(self):
        client = _make_simple_client('{"ok": true}', prompt_tokens=42, completion_tokens=7)
        result, inp, out = await client._generate_response(MESSAGES)
        assert result == {'ok': True}
        assert inp == 42
        assert out == 7

    @pytest.mark.asyncio
    async def test_arbitrary_language_tag_fence(self):
        """Fences with non-json language tags (e.g. ```jsonl, ```text) are stripped."""
        client = _make_simple_client('```jsonl\n{"key": "value"}\n```')
        result, _, _ = await client._generate_response(MESSAGES)
        assert result == {'key': 'value'}

    @pytest.mark.asyncio
    async def test_mixed_case_language_tag(self):
        """Fences with mixed-case language tags (e.g. ```Json) are stripped."""
        client = _make_simple_client('```Json\n{"key": "value"}\n```')
        result, _, _ = await client._generate_response(MESSAGES)
        assert result == {'key': 'value'}

    @pytest.mark.asyncio
    async def test_empty_response_raises(self):
        """An empty LLM response raises EmptyResponseError (not JSONDecodeError)."""
        client = _make_simple_client('')
        with pytest.raises(EmptyResponseError):
            await client._generate_response(MESSAGES)

    @pytest.mark.asyncio
    async def test_whitespace_only_response_raises(self):
        """A whitespace-only LLM response raises EmptyResponseError."""
        client = _make_simple_client('   \n  ')
        with pytest.raises(EmptyResponseError):
            await client._generate_response(MESSAGES)


# ---------------------------------------------------------------------------
# Structured-output-mode tests  (generate_response path)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_defaults_to_json_schema_response_format():
    client, completions = _make_client()

    await client.generate_response(_messages(), response_model=ResponseModel)

    response_format = completions.create_calls[0]['response_format']
    assert response_format['type'] == 'json_schema'
    assert response_format['json_schema']['name'] == 'ResponseModel'
    assert response_format['json_schema']['schema'] == ResponseModel.model_json_schema()


@pytest.mark.asyncio
async def test_json_schema_mode_does_not_inject_schema_into_prompt():
    client, completions = _make_client()
    messages = _messages()

    await client.generate_response(messages, response_model=ResponseModel)

    sent_user_content = completions.create_calls[0]['messages'][-1]['content']
    assert 'Respond with a JSON object in the following format' not in sent_user_content


@pytest.mark.asyncio
async def test_json_object_mode_uses_json_object_and_injects_schema():
    client, completions = _make_client(structured_output_mode='json_object')

    await client.generate_response(_messages(), response_model=ResponseModel)

    call = completions.create_calls[0]
    assert call['response_format'] == {'type': 'json_object'}
    # The schema must be injected into the prompt since the API will not enforce it.
    sent_user_content = call['messages'][-1]['content']
    assert 'Respond with a JSON object in the following format' in sent_user_content
    assert json.dumps(ResponseModel.model_json_schema()) in sent_user_content


@pytest.mark.asyncio
async def test_no_response_model_uses_json_object_without_injection():
    client, completions = _make_client(content='{"any": "thing"}')

    result = await client.generate_response(_messages())

    call = completions.create_calls[0]
    assert call['response_format'] == {'type': 'json_object'}
    assert (
        'Respond with a JSON object in the following format' not in call['messages'][-1]['content']
    )
    assert result == {'any': 'thing'}


@pytest.mark.asyncio
async def test_rate_limit_error_is_translated():
    rate_limit = openai.RateLimitError(
        message='slow down',
        response=SimpleNamespace(status_code=429, headers={}, request=None),
        body=None,
    )
    client, _ = _make_client(error=rate_limit)

    with pytest.raises(RateLimitError):
        await client._generate_response(_messages(), response_model=ResponseModel)


@pytest.mark.asyncio
async def test_empty_content_raises_empty_response_error():
    client, _ = _make_client(content='')

    with pytest.raises(EmptyResponseError):
        await client._generate_response(_messages(), response_model=ResponseModel)


def test_empty_response_error_is_retryable():
    from graphiti_core.llm_client.client import is_server_or_retry_error

    assert is_server_or_retry_error(EmptyResponseError('empty')) is True


@pytest.mark.asyncio
async def test_strips_markdown_code_fence_before_parsing():
    fenced = '```json\n{"foo": "bar"}\n```'
    client, _ = _make_client(content=fenced)

    result = await client.generate_response(_messages(), response_model=ResponseModel)

    assert result == {'foo': 'bar'}
