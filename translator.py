"""Google Gemini API translation client with validation and error handling."""

import json
import re
import time
from typing import Optional

from google import genai
from google.genai import errors, types
import httpx
from pydantic import BaseModel

from config import (
    AUTO_DETECT,
    GEMINI_MODEL,
    LANGUAGES,
    MAX_OUTPUT_TOKENS,
    MAX_TEXT_LENGTH,
    REQUEST_TIMEOUT,
    get_api_key,
)


class TranslationError(Exception):
    """Base class for errors that are safe to show in the UI."""


class MissingAPIKeyError(TranslationError):
    """No API key was configured."""


class InvalidInputError(TranslationError):
    """The text or language selection is invalid."""


class APIError(TranslationError):
    """The translation request failed."""


class TranslationResponse(BaseModel):
    """Structured JSON output expected from Gemini when auto-detecting language."""

    translated_text: str
    detected_source_code: Optional[str] = None


MAX_RETRIES = 1
RETRY_DELAY_SECONDS = 0.25
_RETRYABLE_STATUS_CODES = {500, 502, 503, 504}
_API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z_-]{10,}")

_STATUS_MESSAGES = {
    400: "Bad request. Check the selected languages or input text and try again.",
    401: "Invalid API key. Check GEMINI_API_KEY in .env.",
    403: "Access denied. Check that your GEMINI_API_KEY is valid and permitted in Google AI Studio.",
    404: f"Configured model '{GEMINI_MODEL}' was not found or is unavailable.",
    429: "Quota or rate limit reached. Please wait a moment and try again.",
    503: "Google's Gemini service is temporarily unavailable. Please try again shortly.",
}

_SYSTEM_INSTRUCTION = (
    "Translate accurately and naturally. Preserve meaning and formatting. "
    "Return only the translated text."
)

_AUTO_DETECT_INSTRUCTION = (
    "Translate accurately and naturally. Preserve meaning and formatting. "
    "Return only the JSON object matching the schema."
)

_CODE_BY_LOWER = {code.lower(): code for code in LANGUAGES}
_CODE_BY_NAME_LOWER = {name.lower(): code for code, name in LANGUAGES.items()}
_CLIENT_CACHE = {}


def _get_client(api_key):
    """Reuse the genai.Client for the same client class and API key."""
    client_cls = genai.Client
    cache_key = (id(client_cls), api_key)
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        client = client_cls(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT * 1000),
        )
        _CLIENT_CACHE.clear()
        _CLIENT_CACHE[cache_key] = client
    return client


def validate_request(text, source, target):
    """Raise InvalidInputError when the request cannot be sent."""
    if not isinstance(text, str) or not text.strip():
        raise InvalidInputError("Enter some text to translate.")

    if len(text) > MAX_TEXT_LENGTH:
        raise InvalidInputError(
            f"Text is too long ({len(text)} characters). "
            f"The limit is {MAX_TEXT_LENGTH} characters."
        )

    if source != AUTO_DETECT and source not in LANGUAGES:
        raise InvalidInputError("Select a valid source language.")

    if target not in LANGUAGES:
        raise InvalidInputError("Select a valid target language.")

    if source == target:
        raise InvalidInputError("Source and target languages must be different.")


def _sanitize_error_detail(detail, api_key=None):
    """Return a safe, concise error detail string with any API key redacted."""
    if not isinstance(detail, str) or not detail.strip():
        return ""
    cleaned = " ".join(detail.split())
    if isinstance(api_key, str) and api_key.strip():
        cleaned = cleaned.replace(api_key.strip(), "[REDACTED]")
    cleaned = _API_KEY_PATTERN.sub("[REDACTED]", cleaned)
    if len(cleaned) > 180:
        cleaned = cleaned[:177].rstrip() + "..."
    return cleaned


def _format_api_error(error, api_key=None):
    """Format a google.genai.errors.APIError into a safe, informative UI message."""
    status_code = getattr(error, "code", None)
    status = getattr(error, "status", None)
    detail = _sanitize_error_detail(getattr(error, "message", None), api_key=api_key)

    if status == "RESOURCE_EXHAUSTED" and status_code != 429:
        status_code = 429

    if status_code in _STATUS_MESSAGES:
        base_message = _STATUS_MESSAGES[status_code]
    elif isinstance(status_code, int) and 500 <= status_code < 600:
        base_message = "Google's Gemini service encountered a server error. Please try again."
    else:
        base_message = "Gemini could not complete the translation. Please try again."

    prefix = f"Gemini API error (HTTP {status_code})" if isinstance(status_code, int) and status_code > 0 else "Gemini API error"
    if detail:
        return f"{prefix}: {base_message} ({detail})"
    return f"{prefix}: {base_message}"


def _normalize_language_code(code):
    """Normalize a detected language code or name to a canonical LANGUAGES key."""
    if not isinstance(code, str):
        return None
    cleaned = code.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower in _CODE_BY_LOWER:
        return _CODE_BY_LOWER[lower]
    if lower in _CODE_BY_NAME_LOWER:
        return _CODE_BY_NAME_LOWER[lower]
    base = lower.split("-", 1)[0].split("_", 1)[0]
    if base in _CODE_BY_LOWER:
        return _CODE_BY_LOWER[base]
    return cleaned


def _build_prompt(text, source, target):
    """Build a concise translation prompt for the selected source and target languages."""
    target_name = LANGUAGES[target]
    if source == AUTO_DETECT:
        return (
            f"Detect the source language and translate to {target_name} ({target}):\n"
            f"{text}"
        )

    source_name = LANGUAGES[source]
    return f"Translate from {source_name} ({source}) to {target_name} ({target}):\n{text}"


def _build_config(source):
    """Build low-latency GenerateContentConfig for translation."""
    thinking = types.ThinkingConfig(thinking_budget=0)
    if source == AUTO_DETECT:
        return types.GenerateContentConfig(
            system_instruction=_AUTO_DETECT_INSTRUCTION,
            temperature=0.0,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            thinking_config=thinking,
            response_mime_type="application/json",
            response_schema=TranslationResponse,
        )
    return types.GenerateContentConfig(
        system_instruction=_SYSTEM_INSTRUCTION,
        temperature=0.0,
        max_output_tokens=MAX_OUTPUT_TOKENS,
        thinking_config=thinking,
    )


def _parse_json_response(response):
    """Extract and validate translated_text and detected_source_code from JSON output."""
    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise APIError("Gemini returned an unexpected response. Please try again.")

    try:
        payload = json.loads(raw_text)
    except (ValueError, TypeError):
        raise APIError("Gemini returned an unexpected response. Please try again.") from None

    if not isinstance(payload, dict):
        raise APIError("Gemini returned an unexpected response. Please try again.")

    translated_text = payload.get("translated_text")
    if not isinstance(translated_text, str) or not translated_text:
        raise APIError("Gemini returned an unexpected response. Please try again.")

    return translated_text, payload.get("detected_source_code")


def _parse_text_response(response):
    """Extract and validate plain translated text from Gemini."""
    raw_text = getattr(response, "text", None)
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise APIError("Gemini returned an unexpected response. Please try again.")
    return raw_text.strip()


def _resolve_key(api_key):
    key = get_api_key() if api_key is None else api_key
    if not isinstance(key, str) or not key.strip():
        raise MissingAPIKeyError(
            "No API key found. Add GEMINI_API_KEY to your .env file."
        )
    return key.strip()


def _handle_network_error(exc, cleaned_key):
    if isinstance(exc, errors.APIError):
        raise APIError(_format_api_error(exc, api_key=cleaned_key)) from None
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        raise APIError("The translation request timed out. Please try again.") from None
    if isinstance(exc, (httpx.ConnectError, ConnectionError)):
        raise APIError(
            "Could not reach Google's Gemini service. Check your internet connection."
        ) from None
    if isinstance(exc, httpx.HTTPError):
        raise APIError("A network error occurred. Please try again.") from None
    raise exc


def translate(text, source=AUTO_DETECT, target="en", api_key=None):
    """Translate text in a single API call and return ``{"text": ..., "detected_source": ...}``.

    All raised TranslationError messages are safe to display: they never contain
    the API key, request parameters, or raw response bodies.
    """
    validate_request(text, source, target)
    cleaned_key = _resolve_key(api_key)
    prompt = _build_prompt(text, source, target)
    config = _build_config(source)
    client = _get_client(cleaned_key)

    response = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config,
            )
            break
        except errors.APIError as error:
            status_code = getattr(error, "code", None)
            if status_code in _RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            _handle_network_error(error, cleaned_key)
        except (httpx.TimeoutException, TimeoutError, httpx.ConnectError, ConnectionError, httpx.HTTPError) as error:
            _handle_network_error(error, cleaned_key)

    if source == AUTO_DETECT:
        translated_text, detected = _parse_json_response(response)
        return {
            "text": translated_text,
            "detected_source": _normalize_language_code(detected),
        }

    return {
        "text": _parse_text_response(response),
        "detected_source": None,
    }


def translate_stream(text, source, target, api_key=None):
    """Stream translated text chunks from Gemini in a single API call."""
    validate_request(text, source, target)
    if source == AUTO_DETECT:
        yield translate(text, source, target, api_key=api_key)["text"]
        return

    cleaned_key = _resolve_key(api_key)
    prompt = _build_prompt(text, source, target)
    config = _build_config(source)
    client = _get_client(cleaned_key)

    for attempt in range(MAX_RETRIES + 1):
        yielded = False
        try:
            for chunk in client.models.generate_content_stream(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config,
            ):
                piece = getattr(chunk, "text", None)
                if isinstance(piece, str) and piece:
                    yielded = True
                    yield piece
            if not yielded:
                raise APIError("Gemini returned an unexpected response. Please try again.")
            return
        except errors.APIError as error:
            status_code = getattr(error, "code", None)
            if not yielded and status_code in _RETRYABLE_STATUS_CODES and attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_SECONDS)
                continue
            _handle_network_error(error, cleaned_key)
        except (httpx.TimeoutException, TimeoutError, httpx.ConnectError, ConnectionError, httpx.HTTPError) as error:
            _handle_network_error(error, cleaned_key)
