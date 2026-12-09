# CodeAlpha Language Translator

A clean, browser-based translation tool built with Python and Streamlit. It sends text to the official **Google Gemini API** (via Google AI Studio using the `google-genai` SDK) and displays the translated text.

This is Task 1 of the CodeAlpha Artificial Intelligence Internship.

---

## 1. Features

- Text input with a 5,000-character limit
- Source language selection across 100+ languages
- Target language selection
- Google Gemini API (`gemini-3.5-flash-lite`, free-tier eligible) integration via `google-genai`
- Clear validation and API error messages
- Translation loading indicator
- Clean output area displaying the translated text

## 2. Technologies Used

| Purpose | Technology |
| --- | --- |
| UI | Streamlit |
| SDK | google-genai |
| Configuration | python-dotenv |
| Translation service | Google Gemini API (Google AI Studio) |
| Tests | pytest |
| Language | Python 3.9+ |

## 3. Project Structure

```text
CodeAlpha_LanguageTranslator/
├── app.py                  # Streamlit user interface
├── translator.py           # API client, validation, and error handling
├── config.py               # Environment loading, constants, language list
├── requirements.txt        # Python dependencies
├── .env                    # Your local API key (not committed)
├── .env.example            # Template for .env
├── .gitignore              # Excludes .env, caches, and virtual environments
├── README.md               # This file
└── tests/
    └── test_translator.py  # Mocked unit tests (no API calls, no quota used)
```

## 4. Prerequisites

- Python 3.9 or newer
- A Google AI Studio account and Gemini API key (free tier available)
- Internet access

> **Quota & privacy notice:** The Gemini API free tier has per-project rate and daily limits (RPM/TPM/RPD), and prompts on the free tier may be used by Google to improve its products. Check the current [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing) and [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) in Google AI Studio.

## 5. Installation

### 5.1 Get the project

```bash
cd "J:\project\Code Alpha"
git clone <your-repository-url> CodeAlpha_LanguageTranslator
cd CodeAlpha_LanguageTranslator
```

If you already have the folder, just `cd` into it.

### 5.2 Create a virtual environment

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5.3 Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Google AI Studio Setup

### 6.1 Create a Gemini API key

1. Go to [Google AI Studio](https://aistudio.google.com/).
2. Sign in with your Google account.
3. Open **API keys** and click **Create API key**.
4. Select or create a project and copy the generated key.

Never commit this key to GitHub or paste it into source code.

## 7. Configure the `.env` File

The project already contains a `.env` file (or copy `.env.example` to `.env`). Open it and set your key:

```dotenv
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

Notes:

- **You must provide your own Gemini API key** in `.env` — no key is included in this repository.
- Do not add quotes around the key.
- Do not commit `.env`. It is listed in `.gitignore`.
- `.env.example` is the safe template to share or commit.
- If the key is missing, the app displays a setup message instead of crashing.
- Changing `.env` takes effect on the next app rerun.

## 8. Run the Application

```bash
streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`, and opens it in your browser automatically.

To stop the app, press `Ctrl + C` in the terminal.

## 9. Screenshots

Replace these placeholders with captures from your own run (hide the browser address bar and any API key).

| View | Screenshot |
| --- | --- |
| Main interface — desktop | `![Desktop interface](assets/screenshot-desktop.png)` |
| Translation result | `![Translation result](assets/screenshot-result.png)` |
| Mobile / narrow layout | `![Mobile layout](assets/screenshot-mobile.png)` |
| Missing API key message | `![Configuration message](assets/screenshot-config.png)` |

## 10. Testing

The tests mock the `google-genai` client, so they need no API key, make no network calls, and consume no quota.

```bash
python -m pytest -v
```

Coverage includes UI translation flow and validation (`tests/test_app.py`), structured-output parsing, formatting preservation, empty and oversized input, missing API key, invalid language selections, Gemini API/quota errors with retries, timeouts, connection failures, and malformed API responses (`tests/test_translator.py`).

## 11. Future Improvements

- Batch translation for multiple strings in one request
- Translation history saved locally
- File translation (`.txt`, `.srt`, `.csv`)
- Language-specific voice selection for text-to-speech
- Offline fallback translation model
- Optional deployment to Streamlit Community Cloud with secrets management

## 12. Security Notes

- The API key is read only from the environment / `.env` file.
- No key is hardcoded, logged, or shown in the interface.
- Error messages never include request parameters or raw response bodies.
- API responses are validated before being displayed.
- Requests use a timeout so the UI cannot hang indefinitely.
