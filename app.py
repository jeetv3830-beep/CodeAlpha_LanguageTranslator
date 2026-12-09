"""Streamlit interface for the CodeAlpha Language Translator."""

import streamlit as st

from config import LANGUAGES, MAX_TEXT_LENGTH, get_api_key
from translator import TranslationError, translate

st.set_page_config(page_title="Language Translator", page_icon="🌐", layout="centered")

st.title("Language Translator")

for key, default in (
    ("input_text", ""),
    ("translated_result", ""),
    ("output_text", ""),
    ("source_language", "en"),
    ("target_language", "es"),
):
    st.session_state.setdefault(key, default)

# Synchronize the output widget key before st.text_area(..., key="output_text")
# is instantiated, preventing StreamlitWidgetAlreadyInstantiatedError.
st.session_state["output_text"] = st.session_state["translated_result"]

api_key = get_api_key()
if not api_key:
    st.warning(
        "API key not configured. Create a `.env` file in this folder with "
        "`GEMINI_API_KEY=your_key`, then restart the app."
    )

language_codes = list(LANGUAGES.keys())

col1, col2 = st.columns(2)
with col1:
    st.selectbox(
        "Source language",
        options=language_codes,
        format_func=lambda code: LANGUAGES[code],
        key="source_language",
    )
with col2:
    st.selectbox(
        "Target language",
        options=language_codes,
        format_func=lambda code: LANGUAGES[code],
        key="target_language",
    )

st.text_area(
    "Enter text to translate",
    height=180,
    max_chars=MAX_TEXT_LENGTH,
    key="input_text",
    placeholder="Type or paste text here...",
)

if st.button("Translate", type="primary", use_container_width=True, disabled=not api_key):
    with st.spinner("Translating..."):
        try:
            result = translate(
                st.session_state["input_text"],
                st.session_state["source_language"],
                st.session_state["target_language"],
                api_key,
            )
        except TranslationError as error:
            st.error(str(error))
        except Exception:
            st.error("Something went wrong while translating. Please try again.")
        else:
            st.session_state["translated_result"] = result["text"]
            st.rerun()

st.text_area(
    "Translated text",
    height=180,
    key="output_text",
    disabled=True,
    placeholder="Translation will appear here...",
)
