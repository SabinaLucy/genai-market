---
title: Volarix
emoji: 📈
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Volarix
## Agentic AI Financial Market Stress Intelligence

An intelligent financial market analysis platform integrating agentic AI, machine learning, uncertainty quantification and explainable intelligence to forecast volatility, assess market stress and deliver contextual financial insights.

[![Live Platform](https://img.shields.io/badge/Live_Platform-Volarix-5b21b6?style=for-the-badge)](https://volarix-rouge.vercel.app)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Backend-fbbf24?style=for-the-badge)](https://huggingface.co/spaces/SabinaLucy/volarix)
[![API Docs](https://img.shields.io/badge/API-Documentation-05998b?style=for-the-badge)](https://sabinalucy-volarix.hf.space/docs)

![Agentic AI](https://img.shields.io/badge/AI-Tool_Calling-7c3aed)
![Python](https://img.shields.io/badge/Python-3.10-3776ab?logo=python)
![React](https://img.shields.io/badge/React-19-61dafb?logo=react)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-f7931e?logo=scikitlearn)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-8b5cf6)
![Docker](https://img.shields.io/badge/Docker-Deployment-2496ed?logo=docker)

## Project overview

Volarix is an independently developed research and professional portfolio project that makes financial market stress intelligence accessible to technical and nontechnical users. It focuses on the CBOE Volatility Index (VIX), a measure of expected equity market volatility, and combines quantitative analysis with conversational AI.

- Forecast VIX over 1, 5 and 10 trading days.
- Communicate forecast uncertainty using historically calibrated prediction intervals.
- Distinguish observed market stress from predicted future regimes.
- Explain regime classifier outputs with SHAP.
- Explore historical volatility, comparable periods and strategy backtests.
- Generate market intelligence reports and answer contextual questions using agentic AI.
- Analyze supported images and PDF documents through Ask Volarix.

## Agentic AI architecture

Ask Volarix is a bounded, tool-using AI assistant rather than a standalone text generation interface. It uses an LLM to select analytical tools, retrieve evidence, inspect results and compose a response. The assistant can combine multiple tools for compound questions and historical comparisons.

```mermaid
flowchart TD
    U["User question / image / PDF"] --> C["Conversation and platform context"]
    C --> A["Ask Volarix orchestrator"]
    A --> L["LLM reasoning and tool selection"]
    L --> V["Validated read-only tool execution"]
    V --> M["Market snapshot and forecasts"]
    V --> H["Historical statistics and observations"]
    V --> R["Regime drivers and analogues"]
    V --> N["Headlines and bulletin"]
    V --> B["Backtest and platform knowledge"]
    M --> E["Structured evidence"]
    H --> E
    R --> E
    N --> E
    B --> E
    E --> L
    L --> O["Contextual response"]
```

### Specialized analytical tools

| Tool | Responsibility |
|---|---|
| Market snapshot | Latest available VIX, observation date, source and observed regime |
| Forecast | Horizon-specific VIX forecast and prediction interval |
| Historical statistics | Exact statistics for an inclusive date range |
| History | Historical VIX observations |
| Drivers | Local regime classifier SHAP explanations |
| Analogues | Historical VIX pattern matches and observed subsequent outcomes |
| Headlines | Available financial headlines, dates and source links |
| Bulletin | Market intelligence report |
| Backtest | Historical strategy evaluation |
| Platform knowledge | Verified features, navigation and limitations |

The orchestration layer supports up to four tool rounds and twelve executions per request, caches repeated calls within the request, validates tool arguments and handles unavailable evidence. It uses Anthropic's Claude API for tool selection and response synthesis. This is a single orchestrator with specialized tools, not ten independent autonomous agents.

Ask Volarix supports adaptive, simple, detailed and technical responses, conversation context, Markdown, mathematical notation, code and multimodal inputs. Market Explorer supplies context about the selected view to help the assistant explain charts and comparisons. The system is designed to distinguish client context from verified market observations.

## System architecture

```mermaid
flowchart TD
    Y["Yahoo Finance / VIX"] --> D["Data ingestion and feature engineering"]
    F["FRED economic indicators"] --> D
    N["NewsAPI and sentiment analysis"] --> D
    D --> S["Historical dataset and model artifacts"]
    S --> P["Ridge forecasting and conformal calibration"]
    S --> R["Regime classifier and SHAP"]
    S --> H["Historical analysis and backtesting"]
    P --> API["FastAPI / Hugging Face Spaces"]
    R --> API
    H --> API
    API --> A["Agentic AI orchestration"]
    A --> API
    API --> UI["React / Vite / Vercel"]
    UI --> U["Interactive financial intelligence platform"]
```

## Machine learning and uncertainty

### Production volatility forecasting

The production API uses VIX-only Ridge regression with standardized features derived from historical log changes, moving averages and volatility. Separate models estimate the 1, 5 and 10 trading day targets in log-change space and transform predictions back into VIX levels.

The implementation uses chronological training and calibration, a purged boundary and 252 calibration observations per horizon. The calibrated model is kept fixed rather than refitted on calibration labels.

### Prediction intervals

Conformal-style residual calibration targets nominal 90% coverage using absolute log-scale forecast errors. The interval is transformed back to the VIX scale. Historical calibration does not guarantee future coverage, especially under changing market conditions.

### Market regime intelligence

| Observed VIX | Regime |
|---|---|
| Below 20 | LOW |
| 20 to below 30 | ELEVATED |
| 30 or above | CRISIS |

The observed regime is determined by observed VIX. Separately, the regime classifier estimates the target regime five trading days ahead. Its raw class probabilities are uncalibrated and are not crash probabilities or transition probabilities.

### Explainable AI

SHAP explains the predicted five-day regime classifier's raw class margin when local explanations are available. Positive and negative contributions support or oppose that class margin. These contributions are not causal effects, probability changes or explanations of the Ridge forecast. Historical feature importance is presented separately.

### Research and evaluation

The project includes research into deep learning, tree-based models, time series forecasting, sentiment analysis and strategy evaluation. LSTM and other experimental approaches should not be confused with the current production Ridge model.

Evaluation focuses on chronological forecast assessment, empirical interval coverage, regime classification and historical risk-adjusted strategy performance. The repository's notebooks, tests and model artifacts provide the research record. Numerical performance claims require a reproducible evaluation with a specified dataset, period and model version.

Historical backtesting compares strategy behavior against a buy-and-hold baseline. Historical analogues report observed subsequent VIX changes rather than predictions or estimated future probabilities.

## Explore the platform

| Page | Capabilities |
|---|---|
| Overview | Latest available VIX, historical trend, forecast horizons, prediction intervals, regime probabilities and financial news |
| AI Intelligence | AI-generated market stress reports and financial intelligence |
| Regime Analysis | Market stress classification, SHAP drivers and strategy evaluation |
| Ask Volarix | Agentic financial assistant, contextual questions, images and PDFs |
| Market Explorer | Historical VIX, stress calendar, period comparisons, major events, historical pattern finder and embedded AI assistance |
| My Workspace | Market monitoring widgets, saved snapshots, local VIX threshold alerts and quick actions |
| About | Project architecture, methodology, technology and developer information |

The frontend supports responsive desktop and mobile layouts, light and dark themes, accessible financial explanations and interactive visualizations. Workspace alerts and snapshots are local browser features, not a server-side notification or brokerage service.

[Explore the live platform](https://volarix-rouge.vercel.app)

## Data engineering and MLOps

| Source | Role |
|---|---|
| Yahoo Finance | VIX and financial price observations |
| FRED | Macroeconomic indicators |
| NewsAPI | Financial headlines |
| FinBERT | Financial sentiment research and processing |
| Hugging Face Hub | Model artifact storage |
| GitHub Actions | Automated data pipeline and regression workflows |

The data pipeline maintains historical observations and engineered features. The API distinguishes the latest available market observation from the completed daily observation used as the forecast origin. Missing or unavailable data should not be replaced by invented observations.

Market feeds may be delayed. Forecasts and historical statistics are tied to their actual observation dates.

## Technology stack

| Layer | Technologies |
|---|---|
| Agentic AI | Anthropic Claude API, Python tool orchestration, structured tool schemas |
| Machine learning | Scikit-learn, Ridge, XGBoost, PyTorch, SHAP |
| Data science | NumPy, pandas, SciPy, statistical modeling and conformal calibration |
| NLP | Transformers, FinBERT |
| Backend | Python, FastAPI, Pydantic, Uvicorn, SlowAPI |
| Frontend | React 19, Vite, Recharts, CSS, Axios, Markdown and KaTeX |
| Deployment | Docker, Hugging Face Spaces, Vercel, GitHub Actions |

The stack includes research and production components; not every listed model is used in live inference.

## API reference

Base URL: [sabinalucy-volarix.hf.space](https://sabinalucy-volarix.hf.space)

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Service and model health |
| GET | /models | Model metadata |
| GET | /latest | Latest market observation and regime |
| POST | /predict | VIX forecast and prediction interval |
| GET | /vix/history | Historical VIX observations |
| GET | /headlines | Financial headlines |
| GET | /bulletin | AI market intelligence report |
| POST | /ask | Agentic conversational assistant |
| POST | /ask/upload | Multimodal assistant |
| GET | /shap | Regime classifier explanations |
| GET | /analogues | Historical pattern comparisons |
| GET | /backtest | Historical strategy evaluation |

[Interactive OpenAPI documentation](https://sabinalucy-volarix.hf.space/docs)

## Repository structure

```text
genai-market/
├── api/
│   ├── main.py
│   ├── ask_assistant.py
│   ├── ask_tools.py
│   ├── platform_knowledge.py
│   └── page_context.py
├── src/
│   ├── ridge_forecast.py
│   ├── explainability.py
│   └── bulletin_generator.py
├── scripts/
├── notebooks/
├── data/processed/
├── tests/
├── frontend/
│   ├── src/
│   │   ├── pages/
│   │   ├── components/
│   │   ├── styles/
│   │   ├── api.js
│   │   └── useVolarix.js
│   └── package.json
├── .github/workflows/
├── requirements.deploy.txt
└── Dockerfile
```

## Local development

```bash
git clone https://github.com/SabinaLucy/genai-market.git
cd genai-market
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

The frontend uses the deployed API by default. To use a local backend, review the API base URL configuration and any direct API references in the frontend.

### Backend

Use a compatible Python environment (the deployment Dockerfile uses Python 3.10).

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
pip install -r requirements.deploy.txt
uvicorn api.main:app --reload --port 7860
```

Configure required data-provider credentials and Hugging Face access through server-side environment variables, including ANTHROPIC_API_KEY, FRED_API_KEY, NEWSAPI_KEY and HF_TOKEN where required. Never commit credentials or expose them in frontend code. Model artifacts and historical data must be available for backend initialization.

### Build and tests

```bash
cd frontend
npm run build
npm run lint
```

Run backend regression tests from the repository root in an appropriately configured environment. The repository includes tests for forecasting alignment, API behavior and assistant functionality.

## Responsible AI, security and limitations

- The assistant's analytical tools are read-only and bounded; it does not execute trades or manage investments.
- Tool inputs are validated, and repeated calls are cached within a request.
- Assistant text and upload endpoints share a limit of 10 requests per hour; bulletin generation is limited to 5 requests per hour.
- Supported uploads include PNG, JPEG, WebP, GIF and PDF. Images are limited to 5 MB and PDFs to 10 MB. The application processes uploads in memory; content is sent to the AI provider for analysis.
- Prompt-injection defenses and protected-information handling reduce risk but do not guarantee immunity to adversarial inputs.
- AI responses can be incomplete or incorrect. Data availability, provider limits and historical model assumptions constrain the system.
- Historical results do not guarantee future performance. Prediction intervals and classifier probabilities have different meanings.

Volarix is an educational, research and professional portfolio project, not an investment advisory service. Its outputs are for informational purposes only.

## About the developer

**Sabina Bimbi** — AI/ML Engineer and Data Scientist

Michigan Technological University

- PhD in Computational Sciences & Engineering
- M.S. Data Science
- BSc IT, specializing in Software Engineering

Volarix demonstrates the integration of agentic AI, machine learning, explainable intelligence, data engineering and full stack software engineering in an independently developed financial intelligence platform.

[Personal Portfolio](https://sabinabimbi.dev) · [GitHub](https://github.com/SabinaLucy) · [LinkedIn](https://linkedin.com/in/sabinalucy)

---

**Built for insight. Not certainty.**
