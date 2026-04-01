# Tech Stock Sentiment LLM

A Python-based sentiment analysis workflow for U.S. tech stock news, built around structured LLM outputs.

The project fetches recent company news for tickers such as `AAPL` and `SNOW`, uses an LLM to generate a normalized sentiment score, label, and short reasoning for each article, and then serves the results through both terminal tables and a Streamlit dashboard.

## Highlights

- Pulls recent U.S. equity news from the Finnhub Company News API
- Uses an LLM with structured JSON output for per-article sentiment classification
- Produces three sentiment fields per news item:
  - `sentiment_score`
  - `sentiment_label`
  - `sentiment_reason`
- Supports OpenAI-compatible endpoints, including Gemini's OpenAI compatibility layer
- Exports results to `sentiment_results.csv`
- Includes a Streamlit UI for tabular review and average sentiment comparison

## What Makes This Different

This project does not rely on simple lexicon-based sentiment scoring alone.  
Instead, it uses an LLM to evaluate each news item in market context and return a structured response constrained to a fixed schema. That makes the output more useful for downstream quant workflows, manual review, and dashboarding.

The analysis pipeline is designed to answer a practical question:

> Given a recent news item, is it short-term bullish, neutral, or bearish for a target U.S. tech stock, and why?

## Architecture

The implementation is currently centered in `main.py`, but separated by responsibility:

- `config`: load and validate environment variables
- `news_client`: fetch recent company news from Finnhub
- `normalize`: clean and standardize raw API payloads into a DataFrame
- `sentiment`: call an LLM and parse structured outputs
- `report`: print terminal tables with `rich`
- `export`: save results to CSV for downstream use

The web UI in `app.py` reads the exported CSV and renders:

- an interactive dashboard
- a wrapped news table
- an average sentiment comparison chart

## Tech Stack

- Python 3.10+
- pandas
- rich
- streamlit
- OpenAI Python SDK
- deep-translator
- Finnhub API

## Repository Structure

```text
.
├── app.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── INSTRUCTIONS.md
```

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Copy the example environment file:

```bash
cp .env.example .env
```

Minimum required configuration:

```env
FINNHUB_API_KEY=your_finnhub_api_key_here
LLM_API_KEY=your_llm_api_key_here
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=
TICKERS=AAPL,SNOW
LOOKBACK_DAYS=7
MAX_NEWS_PER_SYMBOL=20
LLM_TIMEOUT_SECONDS=60
SENTIMENT_BATCH_SIZE=8
LLM_CONCURRENCY=2
```

Notes:

- Leave `LLM_BASE_URL` empty to use the default OpenAI API base URL.
- To use Gemini's OpenAI compatibility endpoint, configure:

```env
LLM_MODEL=gemini-2.5-flash
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

## Run the Pipeline

Generate the latest sentiment dataset:

```bash
python main.py
```

This will:

- fetch recent news
- analyze each item with the configured LLM
- print summary/detail tables in the terminal
- save results to `sentiment_results.csv`

## Launch the Dashboard

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Output Schema

The exported `sentiment_results.csv` includes fields such as:

- `symbol`
- `published_at`
- `headline`
- `headline_zh`
- `headline_bilingual`
- `summary`
- `sentiment_label`
- `sentiment_score`
- `sentiment_reason`

## Git Hygiene

The repository is configured to exclude local and sensitive artifacts such as:

- `.env`
- virtual environments
- `sentiment_results.csv`
- `__pycache__`
- `.DS_Store`

## Known Limitations

- LLM quality depends on model capability, network stability, and API quota
- Gemini's compatibility endpoint may not support every OpenAI API surface; the code falls back when needed
- Translation and LLM inference both add latency
- Some third-party news items mention a ticker only indirectly, which can still affect sentiment interpretation
