"""Image input: canonical blocks, capability gate, transport, read_file."""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from ankaloop.agent import Agent
from ankaloop.config import AnkaloopConfig, ChatConfig, ModelConfig, _decode_model_config, _encode_model_config
from ankaloop.content import (
    IMAGE_TOKEN_ESTIMATE,
    NON_VISION_TOOL_IMAGE_PLACEHOLDER,
    NON_VISION_USER_IMAGE_PLACEHOLDER,
    ImageInputError,
    anthropic_tool_content,
    build_user_content,
    content_has_images,
    content_images,
    content_text,
    downgrade_images_for_model,
    image_block,
    openai_content_parts,
    prepend_text,
    strip_images_from_messages,
    validate_image,
)
from ankaloop.llm import (
    AnyLLMClient,
    LLMResponse,
    OpenAIResponsesClient,
    _prepare_chat_completion_messages,
    _responses_input_items,
)
from ankaloop.models_db import resolve_model_supports_images
from ankaloop.server import ServerConfig, create_app
from ankaloop.server.session_manager import get_session_manager
from ankaloop.tools import ReadFileTool, ToolResult, create_default_tool_registry

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
PNG_B64 = base64.b64encode(PNG_BYTES).decode()
PNG_INPUT = {"data": PNG_B64, "mime_type": "image/png"}
PNG_BLOCK = {"type": "image", "data": PNG_B64, "mime_type": "image/png"}


@contextmanager
def _agent_env(tmp_path: Path):
    cfg = AnkaloopConfig(servers={}, chat=ChatConfig(model="test-model", api_key="test-key"))
    with (
        patch("ankaloop.agent.CONFIG_DIR", tmp_path / ".config" / "ankaloop"),
        patch("ankaloop.agent.load_config", return_value=cfg),
        patch("ankaloop.agent.get_memory_manager"),
        patch("ankaloop.agent.get_transcript_store"),
        patch("ankaloop.turn_service.TurnService._maybe_discover_gateway_metadata"),
    ):
        yield


# -- content blocks ---------------------------------------------------------


def test_validate_image_builds_canonical_block():
    block = validate_image(PNG_INPUT)
    assert block == PNG_BLOCK


def test_validate_image_accepts_camel_case_mime_and_type():
    block = validate_image({"type": "image", "data": PNG_B64, "mimeType": "image/png"})
    assert block == PNG_BLOCK


def test_validate_image_infers_mime_when_omitted():
    assert validate_image({"data": PNG_B64}) == PNG_BLOCK
    assert validate_image({"data": PNG_B64, "mime_type": ""}) == PNG_BLOCK
    jpeg_b64 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"\x00" * 8).decode()
    assert validate_image({"data": jpeg_b64}) == {
        "type": "image",
        "data": jpeg_b64,
        "mime_type": "image/jpeg",
    }


@pytest.mark.parametrize(
    "bad, match",
    [
        ({"data": ""}, "data is required"),
        ({"data": "not base64!"}, "not valid base64"),
        ({"data": base64.b64encode(b"hello").decode(), "mime_type": "image/png"}, "not a supported image"),
        ({"data": PNG_B64, "mime_type": "image/jpeg"}, "does not match"),
        ({"data": PNG_B64, "mime_type": "image/svg+xml"}, "unsupported image type"),
        ({"type": "text", "data": PNG_B64}, "unsupported content block type"),
    ],
)
def test_validate_image_rejects_bad_payloads(bad, match):
    with pytest.raises(ImageInputError, match=match):
        validate_image(bad)


def test_validate_image_rejects_oversized_payload(monkeypatch):
    import ankaloop.content as content_mod

    monkeypatch.setattr(content_mod, "MAX_IMAGE_BYTES", 10)
    with pytest.raises(ImageInputError, match="limit is 10"):
        validate_image(PNG_INPUT)


def test_normalize_images_caps_the_image_count():
    from ankaloop.content import MAX_IMAGES, normalize_images

    with pytest.raises(ImageInputError, match=f"at most {MAX_IMAGES}"):
        normalize_images([PNG_INPUT] * (MAX_IMAGES + 1))


@pytest.mark.parametrize("bad", [5, "not-a-list", PNG_INPUT])
def test_normalize_images_rejects_non_sequence_payloads(bad):
    from ankaloop.content import normalize_images

    with pytest.raises(ImageInputError, match="list of image objects"):
        normalize_images(bad)


def test_build_user_content_keeps_strings_for_text_only():
    assert build_user_content("hello") == "hello"
    assert build_user_content("hello", []) == "hello"
    assert build_user_content("hello", [PNG_INPUT]) == [
        {"type": "text", "text": "hello"},
        PNG_BLOCK,
    ]
    assert build_user_content("", [PNG_INPUT]) == [PNG_BLOCK]


def test_content_helpers_extract_text_and_images():
    content = build_user_content("look at this", [PNG_INPUT])
    assert content_text(content) == "look at this"
    assert content_images(content) == [PNG_BLOCK]
    assert content_has_images(content) is True
    assert content_has_images("plain") is False


def test_prepend_text_handles_string_and_block_lists():
    assert prepend_text("hi", "prefix") == "prefix\n\nhi"
    assert prepend_text("", "prefix") == "prefix"
    assert prepend_text([{"type": "text", "text": "hi"}, PNG_BLOCK], "prefix") == [
        {"type": "text", "text": "prefix"},
        {"type": "text", "text": "hi"},
        PNG_BLOCK,
    ]


def test_downgrade_images_for_model_uses_role_placeholders():
    messages = [
        {"role": "user", "content": build_user_content("hi", [PNG_INPUT, PNG_INPUT])},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": [
                {"type": "text", "text": "Read image file a.png [image/png]"},
                PNG_BLOCK,
            ],
        },
        {"role": "assistant", "content": "ok"},
    ]
    downgraded = downgrade_images_for_model(messages, supports_images=False)
    assert downgraded[0]["content"] == [
        {"type": "text", "text": "hi"},
        {"type": "text", "text": NON_VISION_USER_IMAGE_PLACEHOLDER},
    ]
    assert downgraded[1]["content"] == [
        {"type": "text", "text": "Read image file a.png [image/png]"},
        {"type": "text", "text": NON_VISION_TOOL_IMAGE_PLACEHOLDER},
    ]
    assert downgraded[2] == messages[2]
    # The stored messages are untouched.
    assert content_has_images(messages[0]["content"])


def test_downgrade_images_for_model_passes_through_for_vision_models():
    messages = [{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}]
    assert downgrade_images_for_model(messages, supports_images=True) == messages


def test_strip_images_from_messages_marks_images():
    messages = [{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}]
    stripped = strip_images_from_messages(messages)
    assert stripped[0]["content"] == [
        {"type": "text", "text": "hi"},
        {"type": "text", "text": "[image attached]"},
    ]


def test_openai_parts_and_anthropic_tool_content():
    parts = openai_content_parts(build_user_content("hi", [PNG_INPUT]))
    assert parts[0] == {"type": "text", "text": "hi"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == f"data:image/png;base64,{PNG_B64}"

    blocks = anthropic_tool_content(
        [
            {"type": "text", "text": "Read image"},
            PNG_BLOCK,
        ]
    )
    assert blocks == [
        {"type": "text", "text": "Read image"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}},
    ]


# -- capability resolution --------------------------------------------------


def test_model_config_encodes_and_decodes_supports_images():
    decoded = _decode_model_config({"model_id": "m", "supports_images": True})
    assert decoded is not None and decoded.supports_images is True
    assert _encode_model_config(decoded) == {"model_id": "m", "supports_images": True}
    assert _encode_model_config(ModelConfig()) is None
    with pytest.raises(ValueError, match="supports_images"):
        _decode_model_config({"model_id": "m", "supports_images": "yes"})


def test_resolve_model_supports_images_prefers_explicit_override():
    assert resolve_model_supports_images("m", model_config=ModelConfig(supports_images=True)) is True
    assert resolve_model_supports_images("m", model_config=ModelConfig(supports_images=False)) is False


def test_resolve_model_supports_images_uses_database_modalities(monkeypatch):
    monkeypatch.setattr("ankaloop.models_db.lookup_modalities_from_database", lambda *_a, **_k: ["text", "image"])
    assert resolve_model_supports_images("m") is True
    monkeypatch.setattr("ankaloop.models_db.lookup_modalities_from_database", lambda *_a, **_k: ["text"])
    assert resolve_model_supports_images("m") is False
    monkeypatch.setattr("ankaloop.models_db.lookup_modalities_from_database", lambda *_a, **_k: None)
    assert resolve_model_supports_images("m") is False


# -- provider message conversion -------------------------------------------


def test_chat_completion_messages_convert_user_images():
    messages = [{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}]
    converted = _prepare_chat_completion_messages(messages, supports_images=True)
    assert converted[0]["content"] == [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}},
    ]


def test_chat_completion_messages_downgrade_for_text_only_models():
    messages = [{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}]
    converted = _prepare_chat_completion_messages(messages, supports_images=False)
    assert converted[0]["content"] == [
        {"type": "text", "text": "hi"},
        {"type": "text", "text": NON_VISION_USER_IMAGE_PLACEHOLDER},
    ]


def test_chat_completion_moves_tool_images_after_tool_results():
    messages = [
        {"role": "user", "content": "read it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": [
                {"type": "text", "text": "Read image file a.png [image/png]"},
                PNG_BLOCK,
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "read_file", "content": [PNG_BLOCK]},
    ]
    converted = _prepare_chat_completion_messages(messages, supports_images=True)
    assert converted[2]["content"] == "Read image file a.png [image/png]"
    assert converted[3]["role"] == "user"
    assert converted[3]["content"][0] == {"type": "text", "text": "Attached image(s) from tool result:"}
    assert converted[3]["content"][1]["type"] == "image_url"
    # The second tool result had only an image, so its text placeholder is used.
    assert converted[5]["content"] == "(see attached image)"
    assert converted[6]["role"] == "user"
    assert converted[6]["content"][1]["type"] == "image_url"


def test_chat_completion_keeps_tool_images_in_tool_message_for_anthropic():
    messages = [
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": [
                {"type": "text", "text": "Read image file a.png [image/png]"},
                PNG_BLOCK,
            ],
        },
    ]
    converted = _prepare_chat_completion_messages(messages, supports_images=True, anthropic_tools=True)
    assert len(converted) == 1
    assert converted[0]["role"] == "tool"
    assert converted[0]["content"][1]["type"] == "image"
    assert converted[0]["content"][1]["source"]["media_type"] == "image/png"


def test_responses_input_items_convert_user_and_tool_images():
    messages = [
        {"role": "user", "content": build_user_content("hi", [PNG_INPUT])},
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "read_file",
            "content": [
                {"type": "text", "text": "Read image"},
                PNG_BLOCK,
            ],
        },
    ]
    converted = _responses_input_items(messages, supports_images=True)
    assert converted[0]["content"] == [
        {"type": "input_text", "text": "hi"},
        {"type": "input_image", "image_url": f"data:image/png;base64,{PNG_B64}"},
    ]
    assert converted[1] == {"type": "function_call_output", "call_id": "c1", "output": "Read image"}
    assert converted[2]["role"] == "user"
    assert converted[2]["content"][0] == {"type": "input_text", "text": "Attached image(s) from tool result:"}
    assert converted[2]["content"][1]["type"] == "input_image"


def test_anyllm_client_sends_images_to_the_provider():
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    with patch("any_llm.AnyLLM.create", return_value=SimpleNamespace(completion=fake_completion)):
        client = AnyLLMClient(
            "openai",
            "https://gateway/v1",
            "key",
            "vision-model",
            model_config=ModelConfig(model_id="vision-model", supports_images=True),
        )
        resp = client.chat([{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}])

    assert resp.content == "ok"
    content = seen["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "hi"}
    assert content[1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_B64}"}}


def test_anyllm_client_downgrades_images_for_text_only_model():
    seen = {}

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None, reasoning_content=None),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    with patch("any_llm.AnyLLM.create", return_value=SimpleNamespace(completion=fake_completion)):
        client = AnyLLMClient(
            "openai",
            "https://gateway/v1",
            "key",
            "text-model",
            model_config=ModelConfig(model_id="text-model", supports_images=False),
        )
        client.chat([{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}])

    content = seen["messages"][0]["content"]
    assert content[1] == {"type": "text", "text": NON_VISION_USER_IMAGE_PLACEHOLDER}
    assert "image_url" not in json.dumps(seen["messages"])


def test_responses_client_convert_messages_can_keep_images():
    converted = OpenAIResponsesClient._convert_messages(
        [{"role": "user", "content": build_user_content("hi", [PNG_INPUT])}],
        supports_images=True,
    )
    assert converted[0]["content"][1]["type"] == "input_image"


# -- read_file images -------------------------------------------------------


def test_read_file_returns_an_image_block_for_an_image(tmp_path):
    image_path = tmp_path / "shot.png"
    image_path.write_bytes(PNG_BYTES)
    result = ReadFileTool().execute(str(image_path))
    assert isinstance(result, ToolResult) and result.success
    assert result.content == f"Read image file {image_path} [image/png]"
    assert result.images == [PNG_BLOCK]
    assert result.metadata["mime_type"] == "image/png"


def test_read_file_still_reads_text_files(tmp_path):
    text_path = tmp_path / "note.txt"
    text_path.write_text("hello world\n", encoding="utf-8")
    result = ReadFileTool().execute(str(text_path))
    assert result.success and "hello world" in result.content
    assert result.images == []


def test_read_file_rejects_an_oversized_image(tmp_path, monkeypatch):
    import ankaloop.content as content_mod

    monkeypatch.setattr(content_mod, "MAX_IMAGE_BYTES", 10)
    image_path = tmp_path / "big.png"
    image_path.write_bytes(PNG_BYTES)
    result = ReadFileTool().execute(str(image_path))
    assert result.success is False
    assert "inline image limit" in (result.error or "")


# -- transport: runtime, agent, steering, server ----------------------------


@pytest.mark.asyncio
async def test_agent_turn_with_images_stores_blocks_and_passes_them_to_the_llm(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="image-turn")
        requests: list[list[dict]] = []

        async def fake_llm(*_args, **kwargs):
            requests.append(deepcopy(kwargs["messages"]))
            return LLMResponse(content="a red square")

        agent._call_llm = fake_llm
        result = await agent._process_message(
            "what is this?", tmp_path, stream=False, show_progress=False, images=[PNG_INPUT]
        )
        assert result == "a red square"
        user_message = next(m for m in requests[0] if m.get("role") == "user")
        assert user_message["content"] == [
            {"type": "text", "text": "what is this?"},
            PNG_BLOCK,
        ]
        # The canonical session state keeps the image for later turns.
        persisted = next(m for m in agent.conversation_history if m.get("role") == "user")
        assert content_images(persisted["content"]) == [PNG_BLOCK]


@pytest.mark.asyncio
async def test_steer_accepts_images(tmp_path: Path):
    with _agent_env(tmp_path):
        agent = Agent(session_id="image-steer")
        agent.tool_registry.register(create_default_tool_registry(enable_task=False).get_tool("think"))
        requests: list[list[dict]] = []
        responses = [
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "think",
                        "arguments": '{"thought":"one"}',
                    }
                ],
            ),
            LLMResponse(content="done"),
        ]

        async def fake_llm(*_args, **kwargs):
            requests.append(deepcopy(kwargs["messages"]))
            if len(requests) == 1:
                assert agent.steer("look at this", images=[PNG_INPUT])
            return responses.pop(0)

        agent._call_llm = fake_llm
        agent._activate_steering("turn-1")
        assert await agent._process_message("go", tmp_path, stream=False, show_progress=False) == "done"
        agent._deactivate_steering("turn-1")
        assert requests[1][-1]["role"] == "user"
        assert requests[1][-1]["content"] == [
            {"type": "text", "text": "look at this"},
            PNG_BLOCK,
        ]


@pytest.mark.asyncio
async def test_read_file_image_reaches_the_tool_message(tmp_path: Path):
    image_path = tmp_path / "shot.png"
    image_path.write_bytes(PNG_BYTES)
    with _agent_env(tmp_path):
        agent = Agent(session_id="read-image")
        agent.tool_registry.register(create_default_tool_registry(enable_task=False).get_tool("read_file"))
        requests: list[list[dict]] = []
        responses = [
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "read_file",
                        "arguments": json.dumps({"path": str(image_path)}),
                    }
                ],
            ),
            LLMResponse(content="I see it"),
        ]

        async def fake_llm(*_args, **kwargs):
            requests.append(deepcopy(kwargs["messages"]))
            return responses.pop(0)

        agent._call_llm = fake_llm
        result = await agent._process_message("look at shot.png", tmp_path, stream=False, show_progress=False)
        assert result == "I see it"
        tool_message = next(m for m in requests[1] if m.get("role") == "tool")
        assert isinstance(tool_message["content"], list)
        assert tool_message["content"][1] == PNG_BLOCK


def test_server_prompt_accepts_images_and_rejects_invalid_ones():
    app = create_app(ServerConfig(host="127.0.0.1", port=8080, max_sessions=5))
    client = TestClient(app)
    session_id = client.post("/api/v1/sessions", json={"cwd": "/tmp"}).json()["id"]
    managed = __import__("asyncio").run(get_session_manager().get_session(session_id))
    requests = []

    async def process(request):
        requests.append(request)
        return "ok"

    managed.agent._runtime._processor = process

    r = client.post(
        f"/api/v1/sessions/{session_id}/prompt",
        json={
            "content": "what is this",
            "images": [{"data": PNG_B64, "mime_type": "image/png"}],
            "stream": False,
        },
    )
    assert r.status_code == 200
    assert requests[0].prompt == "what is this"
    assert requests[0].images == (PNG_BLOCK,)

    inferred = client.post(
        f"/api/v1/sessions/{session_id}/prompt",
        json={
            "content": "what is this",
            "images": [{"data": PNG_B64}],
            "stream": False,
        },
    )
    assert inferred.status_code == 200
    assert requests[1].images == (PNG_BLOCK,)

    bad = client.post(
        f"/api/v1/sessions/{session_id}/prompt",
        json={
            "content": "x",
            "images": [{"data": base64.b64encode(b"hello").decode(), "mime_type": "image/png"}],
            "stream": False,
        },
    )
    assert bad.status_code == 400
    assert bad.json()["detail"]["code"] == "INVALID_IMAGE"


def test_server_steer_accepts_images():
    app = create_app(ServerConfig(host="127.0.0.1", port=8080, max_sessions=5))
    client = TestClient(app)
    session_id = client.post("/api/v1/sessions", json={"cwd": "/tmp"}).json()["id"]
    managed = __import__("asyncio").run(get_session_manager().get_session(session_id))
    managed.agent.steer = MagicMock(return_value=True)

    r = client.post(
        f"/api/v1/sessions/{session_id}/steer",
        json={
            "content": "",
            "images": [{"data": PNG_B64, "mime_type": "image/png"}],
        },
    )
    assert r.status_code == 200 and r.json()["accepted"] is True
    managed.agent.steer.assert_called_once_with("", images=[PNG_BLOCK])
