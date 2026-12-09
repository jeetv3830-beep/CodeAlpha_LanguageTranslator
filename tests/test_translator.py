"""Tests for the Gemini translation client. All SDK calls are mocked."""

import json

from google.genai import errors as genai_errors
import httpx
import pytest

import config
import translator
from config import (
    AUTO_DETECT,
    GEMINI_MODEL,
    MAX_OUTPUT_TOKENS,
    MAX_TEXT_LENGTH,
    REQUEST_TIMEOUT,
)


class FakeResponse:
    def __init__(self, text=None):
        self.text = text


def success_json(translated_text="Hola", detected_source_code=None):
    return json.dumps(
        {
            "translated_text": translated_text,
            "detected_source_code": detected_source_code,
        }
    )


@pytest.fixture
def with_key(monkeypatch):
    monkeypatch.setattr(translator, "get_api_key", lambda: "test-api-key")


@pytest.fixture
def without_key(monkeypatch):
    monkeypatch.setattr(translator, "get_api_key", lambda: None)


def mock_genai_client(
    monkeypatch,
    response=None,
    error=None,
    side_effects=None,
    stream_chunks=None,
    stream_side_effects=None,
):
    calls = []
    attempt_index = 0
    stream_attempt_index = 0

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            nonlocal attempt_index
            calls.append(
                {
                    "api_key": current_client_meta["api_key"],
                    "http_options": current_client_meta["http_options"],
                    "model": model,
                    "contents": contents,
                    "config": config,
                }
            )
            if side_effects is not None:
                outcome = side_effects[attempt_index]
                attempt_index += 1
                if isinstance(outcome, Exception):
                    raise outcome
                return outcome
            if error:
                raise error
            return response

        def generate_content_stream(self, *, model, contents, config):
            nonlocal stream_attempt_index
            calls.append(
                {
                    "api_key": current_client_meta["api_key"],
                    "http_options": current_client_meta["http_options"],
                    "model": model,
                    "contents": contents,
                    "config": config,
                }
            )
            if stream_side_effects is not None:
                outcome = stream_side_effects[stream_attempt_index]
                stream_attempt_index += 1
                if isinstance(outcome, Exception):
                    raise outcome
                return iter(outcome)
            if error:
                raise error
            return iter(stream_chunks or [])

    current_client_meta = {}

    class FakeClient:
        def __init__(self, *, api_key=None, http_options=None):
            current_client_meta["api_key"] = api_key
            current_client_meta["http_options"] = http_options
            self.models = FakeModels()

    monkeypatch.setattr(translator.genai, "Client", FakeClient)
    monkeypatch.setattr(translator.time, "sleep", lambda _: None)
    return calls


def test_successful_translation_parses_text(with_key, monkeypatch):
    mock_genai_client(
        monkeypatch,
        FakeResponse(text="Hola mundo"),
    )

    result = translator.translate("Hello world", "en", "es", api_key="test-api-key")

    assert result["text"] == "Hola mundo"
    assert result["detected_source"] is None


def test_preserves_multiline_formatting(with_key, monkeypatch):
    formatted = "Line 1\n\n- Item A\n- Item B"
    mock_genai_client(
        monkeypatch,
        FakeResponse(text=formatted),
    )

    result = translator.translate("Line 1\n\n- Item A\n- Item B", "en", "es")

    assert result["text"] == formatted


def test_automatic_detection_is_returned(with_key, monkeypatch):
    mock_genai_client(
        monkeypatch,
        FakeResponse(text=success_json("Bonjour", detected_source_code="en")),
    )

    result = translator.translate("Hello", AUTO_DETECT, "fr")

    assert result["text"] == "Bonjour"
    assert result["detected_source"] == "en"


@pytest.mark.parametrize(
    "raw_code,expected",
    [
        ("zh-cn", "zh-CN"),
        ("English", "en"),
        ("fr-FR", "fr"),
    ],
)
def test_detected_language_code_is_normalized(with_key, monkeypatch, raw_code, expected):
    mock_genai_client(
        monkeypatch,
        FakeResponse(text=success_json("Hola", detected_source_code=raw_code)),
    )

    result = translator.translate("Hello", AUTO_DETECT, "es")

    assert result["detected_source"] == expected


def test_request_uses_expected_model_and_config(with_key, monkeypatch):
    calls = mock_genai_client(
        monkeypatch,
        FakeResponse(text="Bonjour"),
    )

    translator.translate("Hello", "en", "fr")

    call = calls[0]
    assert call["api_key"] == "test-api-key"
    assert call["http_options"].timeout == REQUEST_TIMEOUT * 1000
    assert call["model"] == GEMINI_MODEL
    assert "English (en)" in call["contents"]
    assert "French (fr)" in call["contents"]
    assert "Hello" in call["contents"]
    assert call["config"].temperature == 0.0
    assert call["config"].max_output_tokens == MAX_OUTPUT_TOKENS
    assert call["config"].thinking_config.thinking_budget == 0
    assert "Return only the translated text" in call["config"].system_instruction


def test_explicit_api_key_overrides_environment(monkeypatch):
    monkeypatch.setattr(translator, "get_api_key", lambda: "env-key")
    calls = mock_genai_client(
        monkeypatch,
        FakeResponse(text="Hola"),
    )

    translator.translate("Hi", "en", "es", api_key="explicit-key")

    assert calls[0]["api_key"] == "explicit-key"


def test_translate_stream_yields_chunks_in_single_call(with_key, monkeypatch):
    calls = mock_genai_client(
        monkeypatch,
        stream_chunks=[FakeResponse(text="Hola "), FakeResponse(text="mundo")],
    )

    chunks = list(translator.translate_stream("Hello world", "en", "es"))

    assert chunks == ["Hola ", "mundo"]
    assert len(calls) == 1


def test_translate_stream_retries_transient_503_before_first_chunk(with_key, monkeypatch):
    transient_err = genai_errors.APIError(
        503,
        {"error": {"message": "Service overloaded", "status": "UNAVAILABLE"}},
    )
    calls = mock_genai_client(
        monkeypatch,
        stream_side_effects=[transient_err, [FakeResponse(text="Hola")]],
    )

    chunks = list(translator.translate_stream("Hello", "en", "es"))

    assert chunks == ["Hola"]
    assert len(calls) == 2


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_input_is_rejected(with_key, text):
    with pytest.raises(translator.InvalidInputError, match="Enter some text"):
        translator.translate(text, "en", "es")


def test_oversized_input_is_rejected(with_key):
    with pytest.raises(translator.InvalidInputError, match="too long"):
        translator.translate("a" * (MAX_TEXT_LENGTH + 1), "en", "es")


def test_missing_api_key_is_reported(without_key):
    with pytest.raises(translator.MissingAPIKeyError, match="GEMINI_API_KEY"):
        translator.translate("Hello", "en", "es")


def test_blank_explicit_api_key_is_reported():
    with pytest.raises(translator.MissingAPIKeyError, match="GEMINI_API_KEY"):
        translator.translate("Hello", "en", "es", api_key="  ")


@pytest.mark.parametrize(
    "source,target",
    [
        ("not-a-language", "es"),
        ("en", "not-a-language"),
        ("en", AUTO_DETECT),
        ("en", "en"),
    ],
)
def test_invalid_language_selection_is_rejected(with_key, source, target):
    with pytest.raises(translator.InvalidInputError):
        translator.translate("Hello", source, target)


@pytest.mark.parametrize(
    "status_code,expected_fragment",
    [
        (400, "HTTP 400"),
        (401, "HTTP 401"),
        (403, "HTTP 403"),
        (404, "HTTP 404"),
        (429, "HTTP 429"),
        (500, "HTTP 500"),
        (503, "HTTP 503"),
    ],
)
def test_gemini_api_errors_include_status_code(
    with_key, monkeypatch, status_code, expected_fragment
):
    err = genai_errors.APIError(
        status_code,
        {"error": {"message": "detailed reason", "status": "ERROR"}},
    )
    mock_genai_client(monkeypatch, error=err)

    with pytest.raises(translator.APIError) as exc_info:
        translator.translate("Hello", "en", "es")

    message = str(exc_info.value)
    assert expected_fragment in message
    assert "detailed reason" in message


def test_quota_exhausted_error_reports_quota_message(with_key, monkeypatch):
    err = genai_errors.APIError(
        429,
        {"error": {"message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    calls = mock_genai_client(monkeypatch, error=err)

    with pytest.raises(translator.APIError, match="HTTP 429.*Quota or rate limit"):
        translator.translate("Hello", "en", "es")

    assert len(calls) == 1


def test_temporary_server_error_retries_and_succeeds(with_key, monkeypatch):
    transient_err = genai_errors.APIError(
        503,
        {"error": {"message": "Service overloaded", "status": "UNAVAILABLE"}},
    )
    calls = mock_genai_client(
        monkeypatch,
        side_effects=[transient_err, FakeResponse(text="Hola")],
    )

    result = translator.translate("Hello", "en", "es")

    assert result["text"] == "Hola"
    assert len(calls) == 2


def test_temporary_server_error_stops_after_max_retries(with_key, monkeypatch):
    transient_err = genai_errors.APIError(
        503,
        {"error": {"message": "Service overloaded", "status": "UNAVAILABLE"}},
    )
    calls = mock_genai_client(monkeypatch, error=transient_err)

    with pytest.raises(translator.APIError, match="HTTP 503"):
        translator.translate("Hello", "en", "es")

    assert len(calls) == translator.MAX_RETRIES + 1


def test_non_retryable_error_does_not_retry(with_key, monkeypatch):
    bad_request = genai_errors.APIError(
        400,
        {"error": {"message": "Invalid argument", "status": "INVALID_ARGUMENT"}},
    )
    calls = mock_genai_client(monkeypatch, error=bad_request)

    with pytest.raises(translator.APIError, match="HTTP 400"):
        translator.translate("Hello", "en", "es")

    assert len(calls) == 1


def test_error_messages_never_contain_api_key(with_key, monkeypatch):
    err = genai_errors.APIError(
        403,
        {
            "error": {
                "message": "Bad key test-api-key and AIzaSyDummySecretToken12345",
                "status": "PERMISSION_DENIED",
            }
        },
    )
    mock_genai_client(monkeypatch, error=err)

    with pytest.raises(translator.APIError) as error:
        translator.translate("Hello", "en", "es")

    message = str(error.value)
    assert "test-api-key" not in message
    assert "AIzaSyDummySecretToken12345" not in message
    assert "[REDACTED]" in message


def test_timeout_is_handled(with_key, monkeypatch):
    mock_genai_client(monkeypatch, error=httpx.ReadTimeout("timed out"))

    with pytest.raises(translator.APIError, match="timed out"):
        translator.translate("Hello", "en", "es")


def test_connection_failure_is_handled(with_key, monkeypatch):
    mock_genai_client(monkeypatch, error=httpx.ConnectError("offline"))

    with pytest.raises(translator.APIError, match="internet connection"):
        translator.translate("Hello", "en", "es")


def test_other_network_failure_is_handled(with_key, monkeypatch):
    mock_genai_client(monkeypatch, error=httpx.HTTPError("broken"))

    with pytest.raises(translator.APIError, match="network error"):
        translator.translate("Hello", "en", "es")


@pytest.mark.parametrize(
    "raw_text",
    [
        None,
        "",
        "not json",
        "[]",
        "{}",
        json.dumps({"translated_text": ""}),
        json.dumps({"translated_text": 42}),
    ],
)
def test_unexpected_response_shapes_are_handled(with_key, monkeypatch, raw_text):
    mock_genai_client(monkeypatch, FakeResponse(text=raw_text))

    with pytest.raises(translator.APIError, match="unexpected response"):
        translator.translate("Hello", AUTO_DETECT, "es")


@pytest.mark.parametrize("raw_text", [None, "", "   "])
def test_empty_plain_text_response_is_handled(with_key, monkeypatch, raw_text):
    mock_genai_client(monkeypatch, FakeResponse(text=raw_text))

    with pytest.raises(translator.APIError, match="unexpected response"):
        translator.translate("Hello", "en", "es")


def test_get_api_key_loads_from_env_path_regardless_of_cwd(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=  mock-env-key  \n", encoding="utf-8")
    other_dir = tmp_path / "subdir"
    other_dir.mkdir()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "ENV_PATH", env_file)
    monkeypatch.chdir(other_dir)

    assert config.get_api_key() == "mock-env-key"


def test_get_api_key_returns_none_when_env_key_is_blank(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=   \n", encoding="utf-8")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "ENV_PATH", env_file)

    assert config.get_api_key() is None
