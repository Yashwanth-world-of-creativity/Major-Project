# Smart Suggestions AI — Chrome Extension

An AI-powered Chrome Browser Extension that integrates directly with the **Intelligent Suggestion System** Python ML recommendation engine.

## Key Features
- **Context-Aware Recommendations**: Automatically extracts webpage titles, meta tags, and e-commerce product schema (Amazon, Flipkart, generic JSON-LD).
- **Hybrid ML Model**: Powered by BM25 text retrieval fused with Polars review sentiment and rating scores.
- **Match Score & Explanations**: Displays normalized match percentages (e.g. `95% Match`) and natural language rationale for every recommendation.
- **Feedback Loop**: Integrated 👍 / 👎 thumbs up & thumbs down feedback sending user signals back to the Python backend.
- **Performant & Cached**: Caches tab context in `chrome.storage.local` to minimize network overhead.

## Installation & Setup

### 1. Start the Python Backend
Ensure python dependencies are installed and launch the FastAPI server:

```bash
cd reimagine
python3 backend/app/main.py
```

The server will start at `http://127.0.0.1:8000`.

### 2. Load Extension in Chrome
1. Open Google Chrome and navigate to `chrome://extensions`.
2. Enable **Developer mode** (toggle in the top right corner).
3. Click **Load unpacked**.
4. Select the `reimagine/extension` directory.
5. Click on the extension icon 🤖 in your toolbar while browsing any webpage!
