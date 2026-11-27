# ShopSense AI 2.0

AI-powered product discovery and recommendation platform built with Python, Streamlit, Groq, Hugging Face Sentence Transformers, and FAISS.

## Project overview

ShopSense helps shoppers explore a product catalog using natural-language search, structured filters, session-based preferences, similar-product discovery, value analysis, and product comparison. Recommendations are retrieved from the loaded catalog; the language model is used for query understanding and grounded explanations, not as a source of product records.

**Internship:** Data Alacott Systems  
**Internship task:** Product Recommendation Agent

## Problem statement

Shopping catalogs can be difficult to navigate when users know what they need in ordinary language but do not know which product filters to select. Generic recommendations can also ignore budgets, preferences, or the limits of the available product data.

## Objectives

- Turn natural-language shopping requests into structured product requirements.
- Retrieve relevant products from the existing catalog using semantic search.
- Enforce category, budget, and rating constraints before presenting recommendations.
- Support optional session-only personalization and similar-product discovery.
- Compare products and explain trade-offs using only available catalog data.

## Technologies

- **Python** for application and recommendation logic
- **Streamlit** for the multi-page dashboard and user interface
- **Groq with LangChain** for optional query understanding and explanations
- **Hugging Face Sentence Transformers** for product and query embeddings
- **FAISS** for vector similarity search, with a NumPy fallback
- **Pandas and NumPy** for catalog handling and ranking
- **SQLite** for imported product data and dataset import history
- **unittest** for automated tests

## Architecture

```text
Streamlit pages
      |
Recommendation engine
  |       |           |
Query   FAISS /      Catalog filters,
parser  embeddings   ranking and value analysis
  |       |           |
  +-------+-----------+----> Product catalog (CSV or SQLite)
      |
Optional LangChain/Groq query interpretation and grounded explanation
```

The local query parser provides a fallback when a hosted language model is not configured. Product retrieval and structured filtering remain grounded in the active catalog.

## Features

- Home dashboard and product browsing with category, brand, price, rating, and availability filters.
- Natural-language product search with Groq-assisted requirement extraction when configured.
- Strict category, budget, and minimum-rating filters for recommendations.
- Recommendation reasons and potential trade-offs based on available product fields.
- Optional session preferences for category, brand, budget, and minimum rating.
- Personalized recommendations informed by session search history, wishlist items, and recently viewed products.
- “Discover Similar Products” with up to five alternatives, excluding the selected product.
- Value analysis that distinguishes best value from lowest-price and highest-price options. The score is a heuristic, not a performance measurement.
- Side-by-side comparison of two or three products, including available prices, brands, categories, ratings, specifications, and features.
- CSV/TSV and JSON dataset import with validation, normalization, attribution, and incremental SQLite updates.
- Dark/light theme, wishlist, analytics, and the existing horizontal navigation.

Missing prices, ratings, or specifications are not invented. Comparisons are qualified when currency, category, or product details do not support a fair ranking.

## Project structure

```text
ShopSense-AI-2.0/
├── app.py
├── agent/                 # Recommendation, query, LLM, and comparison logic
├── assets/                # Theme styles
├── data/
│   └── products.csv       # Bundled sample catalog
├── models/                # Product model and embedding utilities
├── services/              # Dataset import, product repository, and services
├── tests/                 # Automated tests
├── utils/                 # App state, configuration, data, and UI helpers
├── vectorstore/           # FAISS/NumPy index implementation
├── views/                 # Streamlit pages
├── .env.example           # Safe configuration template
├── .gitignore
├── README.md
└── requirements.txt
```

The FAISS index, local SQLite database, environment files, and Python caches are generated or local files and are excluded from Git. The sample CSV remains in the repository so the app has a demonstration catalog.

## Installation

```bash
git clone https://github.com/VARDHAN2007/ShopSense-AI-2.0.git
cd ShopSense-AI-2.0
python -m venv .venv
```

Activate the virtual environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment configuration

Create a local `.env` file from the example. Do not commit `.env`.

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS/Linux**

```bash
cp .env.example .env
```

Open `.env` and replace `your_groq_api_key_here` with your own Groq API key. Keep the key private. The application reads `GROQ_API_KEY` from the environment and uses `GROQ_MODEL` to select the Groq model. Groq is optional; the app can use local parsing and grounded fallback responses without a provider key. OpenAI and Hugging Face provider settings are also available as optional alternatives.

## Run the application

From the project directory with the virtual environment activated:

```bash
streamlit run app.py
```

Streamlit prints a local URL in the terminal, typically `http://localhost:8501`.

## Product data and imports

The bundled `data/products.csv` contains 100 sample products across eight categories. It is demonstration data, not live retailer inventory or a source of current prices.

To use another catalog, open **Session & system status → Product dataset management** in the application. Import a CSV/TSV or JSON file and provide its source, license, and source URL. Confirm image-use permission only when the applicable terms allow it. Imported product records are stored in the local SQLite database, which is not uploaded to GitHub.

## Testing

Run the existing test suite:

```bash
python -m unittest discover -s tests
```

Compile the Python modules:

```bash
python -m compileall -q agent views utils tests app.py
```

The tests cover dataset imports, catalog filters, recommendation budget/category/rating constraints, personalized filtering, similar-product behavior, value scoring, and comparison logic.

## Limitations

- Results are limited to products in the active catalog. The bundled catalog is sample data and is not updated from retailers.
- Groq-assisted understanding and explanations require a valid user-provided key and network access. Live provider responses are not guaranteed.
- Embedding model initialization may require a first-time model download or a locally available model.
- Value analysis is a relative heuristic based on available fields, not a product-quality or performance benchmark.
- Personalization is session-based and is not stored as a persistent user profile.
- Imported dataset quality, attribution, license terms, and image permissions remain the dataset provider’s responsibility.

## Future enhancements

- Add optional user-approved persistent preferences and consent controls.
- Add catalog freshness and inventory connectors where authorized data sources are available.
- Improve feature matching with normalized product specifications and category-specific ranking.
- Add deployment automation and CI checks for supported Python versions.
- Add evaluation datasets and measurable recommendation-quality metrics.

## Internship information

- **Organization:** Data Alacott Systems
- **Task:** Product Recommendation Agent
- **Project:** ShopSense AI 2.0

## License and attribution

No license is granted by this README. Review the licenses and attribution requirements of any dataset you import before redistribution. The bundled sample catalog is clearly marked as demonstration data in the application and project documentation.
