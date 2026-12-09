"""UI tests for the simplified app.py using Streamlit's AppTest (all API calls mocked)."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

import config
import translator


class FakeResponse:
    def __init__(self, text):
        self.text = text


def _mock_gemini_sequence(monkeypatch, responses):
    index = 0

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            nonlocal index
            item = responses[index]
            index += 1
            return FakeResponse(json.dumps(item))

    class FakeClient:
        def __init__(self, *, api_key=None, http_options=None):
            self.models = FakeModels()

    monkeypatch.setattr(config, "get_api_key", lambda: "test-api-key")
    monkeypatch.setattr(translator, "get_api_key", lambda: "test-api-key")
    monkeypatch.setattr(translator.genai, "Client", FakeClient)


def test_simplified_ui_translation_flow_and_consecutive_runs(monkeypatch):
    _mock_gemini_sequence(
        monkeypatch,
        [
            {"translated_text": "Hola", "detected_source_code": None},
            {"translated_text": "Bonjour", "detected_source_code": None},
        ],
    )

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path)
    at.run()
    assert not at.exception

    # Only the Translate button should be present
    assert len(at.button) == 1
    assert at.button[0].label == "Translate"

    # First translation: English -> Spanish
    at.text_area(key="input_text").set_value("Hello").run()
    at.button[0].click().run()
    assert not at.exception
    assert at.text_area(key="output_text").value == "Hola"

    # Second consecutive translation: English -> French
    at.selectbox(key="target_language").set_value("fr").run()
    at.text_area(key="input_text").set_value("Hello").run()
    at.button[0].click().run()
    assert not at.exception
    assert at.text_area(key="output_text").value == "Bonjour"


def test_simplified_ui_shows_validation_error_for_empty_input(monkeypatch):
    _mock_gemini_sequence(monkeypatch, [])

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path)
    at.run()

    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) == 1
    assert "Enter some text" in at.error[0].value
