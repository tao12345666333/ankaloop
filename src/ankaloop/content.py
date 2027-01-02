"""Canonical multimodal message content.

Conversation messages keep their OpenAI-style shape (``{"role", "content"}``),
but ``content`` may be a list of canonical blocks:

* ``{"type": "text", "text": "..."}``
* ``{"type": "image", "data": "<base64>", "mime_type": "image/png"}``

Session history stores these blocks as-is (including the image data), so a
later turn can still send an image after switching to a vision model. Provider
format conversion and the model capability gate happen per request in
``llm.py``: a model that does not declare image input receives a text
placeholder instead of the image (following pi's ``transformMessages`` /
``downgradeUnsupportedImages``), never a provider 400 that would break the
conversation for every later turn.
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

#: Image formats supported inline by the major providers.
IMAGE_MIME_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")
#: Inline prompt images are capped to keep one request bounded; callers resize
#: larger images before sending them.
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGES = 8

NON_VISION_USER_IMAGE_PLACEHOLDER = "(image omitted: model does not support images)"
NON_VISION_TOOL_IMAGE_PLACEHOLDER = "(tool image omitted: model does not support images)"

#: Rough per-image cost for context accounting/compaction decisions. Vision
#: models bill an image as a few hundred to ~1.6k tokens depending on size and
#: detail; a fixed estimate keeps compaction from under-counting them.
IMAGE_TOKEN_ESTIMATE = 1024

_MIME_ALIASES = {"image/jpg": "image/jpeg", "image/pjpeg": "image/jpeg"}


class ImageInputError(ValueError):
    """An image payload is malformed or unsupported."""


def _normalize_mime(value: Any) -> str:
    mime = str(value or "").strip().lower()
    if not mime:
        mime = "image/png"
    return _MIME_ALIASES.get(mime, mime)


def detect_image_mime(data: bytes) -> str | None:
    """Return the image MIME type by magic bytes, or None for other files."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def image_block(data: str, mime_type: str = "image/png") -> dict[str, str]:
    """Build a canonical image content block from base64 data."""
    return {"type": "image", "data": data, "mime_type": _normalize_mime(mime_type)}


def validate_image(image: Any) -> dict[str, str]:
    """Validate one image input dict and return its canonical block.

    Accepts ``{"data": "<base64>", "mime_type": "image/png"}`` (also
    ``mimeType`` and an optional ``"type": "image"``). When ``mime_type`` is
    omitted it is inferred from the magic bytes; when declared it must be a
    supported image type and agree with the magic bytes.
    """
    if not isinstance(image, Mapping):
        raise ImageInputError("image must be an object with base64 data")
    raw_type = image.get("type")
    if raw_type not in (None, "", "image"):
        raise ImageInputError(f"unsupported content block type: {raw_type!r}")
    data = image.get("data")
    if not isinstance(data, str) or not data.strip():
        raise ImageInputError("image data is required")
    cleaned = re.sub(r"\s+", "", data)
    try:
        decoded = base64.b64decode(cleaned, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageInputError(f"image data is not valid base64: {exc}") from None
    if not decoded:
        raise ImageInputError("image data is empty")
    if len(decoded) > MAX_IMAGE_BYTES:
        raise ImageInputError(f"image is {len(decoded)} bytes; the limit is {MAX_IMAGE_BYTES}")
    raw_mime = str(image.get("mime_type", image.get("mimeType")) or "").strip()
    declared_mime = _normalize_mime(raw_mime) if raw_mime else None
    if declared_mime is not None and declared_mime not in IMAGE_MIME_TYPES:
        raise ImageInputError(
            f"unsupported image type {declared_mime!r}; expected one of {', '.join(IMAGE_MIME_TYPES)}"
        )
    sniffed = detect_image_mime(decoded)
    if sniffed is None:
        raise ImageInputError("image data is not a supported image (png, jpeg, gif, webp)")
    if declared_mime is not None and sniffed != declared_mime:
        raise ImageInputError(f"declared image type {declared_mime!r} does not match the data ({sniffed!r})")
    mime = declared_mime or sniffed
    return image_block(base64.b64encode(decoded).decode("ascii"), mime)


def normalize_images(images: Iterable[Any] | None) -> list[dict[str, str]]:
    """Validate a sequence of image inputs into canonical blocks."""
    if images is None:
        return []
    if isinstance(images, (str, bytes, bytearray, Mapping)) or not isinstance(images, Iterable):
        raise ImageInputError("images must be a list of image objects")
    items = list(images)
    if len(items) > MAX_IMAGES:
        raise ImageInputError(f"at most {MAX_IMAGES} images per message")
    return [validate_image(image) for image in items]


def build_user_content(text: str, images: Iterable[Any] | None = None) -> str | list[dict[str, Any]]:
    """Build canonical user message content.

    Without images the content stays a plain string, preserving every
    existing text-only path (prompt caching, tests, transcripts). With images
    it becomes a block list: optional text block followed by image blocks.
    """
    blocks = normalize_images(images)
    if not blocks:
        return text
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    content.extend(blocks)
    return content


def is_image_block(block: Any) -> bool:
    return isinstance(block, Mapping) and block.get("type") == "image"


def content_text(content: Any) -> str:
    """Extract the text of a message content value (ignoring images)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, Mapping) and isinstance(block.get("text"), str) and block["text"]
        ]
        return "\n".join(parts)
    return ""


def content_images(content: Any) -> list[dict[str, Any]]:
    """Return the canonical image blocks of a message content value."""
    if not isinstance(content, list):
        return []
    return [dict(block) for block in content if is_image_block(block)]


def content_has_images(content: Any) -> bool:
    return bool(content_images(content))


def messages_have_images(messages: Iterable[Mapping[str, Any]]) -> bool:
    """Whether any message carries a canonical image block."""
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(is_image_block(block) for block in content):
            return True
    return False


def prepend_text(content: Any, prefix: str) -> Any:
    """Prepend a text block/paragraph to a message content value."""
    if not prefix:
        return content
    if isinstance(content, str):
        return f"{prefix}\n\n{content}" if content else prefix
    if isinstance(content, list):
        return [{"type": "text", "text": prefix}, *content]
    return prefix


def image_data_url(block: Mapping[str, Any]) -> str:
    return f"data:{block.get('mime_type', 'image/png')};base64,{block.get('data', '')}"


def _replace_images(content: Any, placeholder: str) -> Any:
    if not isinstance(content, list):
        return content
    result: list[dict[str, Any]] = []
    previous_placeholder = False
    for block in content:
        if is_image_block(block):
            if not previous_placeholder:
                result.append({"type": "text", "text": placeholder})
            previous_placeholder = True
            continue
        copied = dict(block) if isinstance(block, Mapping) else block
        result.append(copied)
        previous_placeholder = isinstance(copied, Mapping) and copied.get("text") == placeholder
    return result


def downgrade_images_for_model(
    messages: Sequence[dict[str, Any]],
    supports_images: bool,
) -> list[dict[str, Any]]:
    """Replace image blocks with text placeholders for a text-only model.

    The stored history is untouched: switching to a vision model later sends
    the original images again. Only a per-request copy is downgraded.
    """
    if supports_images:
        return list(messages)
    downgraded: list[dict[str, Any]] = []
    for message in messages:
        if message.get("role") in {"user", "tool"} and isinstance(message.get("content"), list):
            placeholder = (
                NON_VISION_TOOL_IMAGE_PLACEHOLDER
                if message.get("role") == "tool"
                else NON_VISION_USER_IMAGE_PLACEHOLDER
            )
            if content_has_images(message["content"]):
                updated = dict(message)
                updated["content"] = _replace_images(message["content"], placeholder)
                downgraded.append(updated)
                continue
        downgraded.append(message)
    return downgraded


def openai_content_parts(content: Any) -> str | list[dict[str, Any]]:
    """Convert canonical content into OpenAI chat-completions content parts."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return content_text(content)
    parts: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                part: dict[str, Any] = {"type": "text", "text": text}
                if "cache_control" in block:
                    part["cache_control"] = block["cache_control"]
                parts.append(part)
        elif is_image_block(block):
            part = {"type": "image_url", "image_url": {"url": image_data_url(block)}}
            if "cache_control" in block:
                part["cache_control"] = block["cache_control"]
            parts.append(part)
    return parts


def anthropic_tool_content(content: Any) -> Any:
    """Convert canonical tool-result content into Anthropic content blocks.

    any-llm's Anthropic provider passes a tool message's ``content`` straight
    into the ``tool_result`` block, so canonical image blocks must already be
    in Anthropic form (base64 source) when they arrive there.
    """
    if not isinstance(content, list):
        return content
    blocks: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str) and text:
                blocks.append({"type": "text", "text": text})
        elif is_image_block(block):
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": block.get("mime_type", "image/png"),
                        "data": block.get("data", ""),
                    },
                }
            )
    return blocks


def strip_images_from_messages(
    messages: Sequence[dict[str, Any]],
    placeholder: str = "[image attached]",
) -> list[dict[str, Any]]:
    """Replace image blocks with a text marker for text-only summary callers.

    Compaction and memory-review prompts must never receive base64 image
    payloads, but they should still know an image was part of the turn.
    """
    stripped: list[dict[str, Any]] = []
    for message in messages:
        if (
            message.get("role") in {"user", "tool"}
            and isinstance(message.get("content"), list)
            and content_has_images(message["content"])
        ):
            updated = dict(message)
            updated["content"] = _replace_images(message["content"], placeholder)
            stripped.append(updated)
        else:
            stripped.append(message)
    return stripped
