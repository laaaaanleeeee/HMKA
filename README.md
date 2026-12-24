# Hospital Medication Knowledge Assistant (HMKA)

**Version:** 1.0.0

A Retrieval-Augmented Generation (RAG) application for answering Vietnamese medication-related questions using a collection of drug information documents. The system retrieves relevant information, reranks candidate passages, generates grounded answers with an LLM, and returns source references through a REST API.

## Overview

Finding specific medication information across multiple documents can be time-consuming. HMKA aims to make this process easier by allowing users to ask questions in natural language and receive answers grounded in retrieved drug information.

The system is designed to prioritize source-grounded responses and avoid answering unsupported questions with fabricated information.

### Key Features

- **Hybrid Retrieval:** Combines semantic vector search and BM25 keyword search.
- **Reciprocal Rank Fusion (RRF):** Combines rankings from different retrieval methods.
- **Cross-Encoder Reranking:** Uses BGE reranking to improve the relevance of retrieved passages.
- **RAG Pipeline:** Builds context from retrieved documents and generates answers using an OpenAI-compatible LLM API.
- **Query Rewriting:** Uses conversation history to help interpret follow-up questions.
- **Source References:** Returns drug names, document sections, and source URLs.
- **Conversation History:** Stores user and assistant messages in SQLite.
- **Drug Recognition:** Detects drug and ingredient names in the question, with or without accents, and searches only the pages of those drugs.
- **Two-Drug Questions:** Compares drugs topic by topic, and checks interactions, contraindications, and precautions of both when asked about using them together.
- **Drug Lists:** Questions such as "which drugs treat hypertension" cover many drugs, one passage each.
- **Typo Suggestions:** A misspelt drug name gets a "did you mean" question; it is never corrected silently.
- **Out-of-Scope Handling:** Returns a predefined response for off-topic questions and for drugs that are not in the data.
- **Chat Interface:** A responsive web page with source links, conversation history, and dark mode, served by the API itself.
- **Emergency Warning:** Questions about overdose, poisoning, or danger signs start with advice to call 115. Fixed rules run first; the LLM checks questions they let through.
- **Self-Harm Safeguard:** Questions about suicide or lethal doses get advice on finding help, never a dose.
- **REST API:** Provides endpoints through FastAPI.
- **Docker Support:** Runs the application using Docker Compose.

## System Architecture

```mermaid
flowchart TD
    A["User Question"] --> B["FastAPI"]
    B --> C["Query Processing"]
    C --> D["Embedding Search"]
    C --> E["BM25 Search"]
    D --> F["Hybrid Retrieval with RRF"]
    E --> F
    F --> G["BGE Reranker"]
    G --> H["Intent and Result Filtering"]
    H --> I["Context Builder"]
    I --> J["Prompt Builder"]
    J --> K["LLM API"]
    K --> L["Answer and Source References"]
    L --> M["FastAPI Response"]
    B --> N["SQLite Conversation History"]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| API Framework | FastAPI |
| API Server | Uvicorn |
| Embedding Model | `BAAI/bge-m3` |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 (`rank-bm25`) |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking Model | `BAAI/bge-reranker-v2-m3` |
| LLM | `jpt/gpt-5.6-luna` via an OpenAI-compatible API |
| Conversation Storage | SQLite and SQLAlchemy |
| Deployment | Docker and Docker Compose |

## RAG Workflow

1. **Query processing:** Receives the user's question and optionally uses recent conversation history to rewrite follow-up queries.
2. **Drug recognition and hybrid retrieval:** Limits the search to the drugs named in the question, then retrieves candidate passages using semantic embeddings and BM25 keyword matching.
3. **Rank fusion:** Combines retrieval rankings using Reciprocal Rank Fusion.
4. **Reranking:** Applies a BGE cross-encoder reranker to prioritize relevant passages.
5. **Filtering:** Keeps the sections that match the type of question. If no known drug is named, passages with a low reranker score are dropped.
6. **Context construction:** Formats selected passages with drug names, section titles, and source URLs.
7. **Answer generation:** Sends the question and retrieved context to the LLM with grounding instructions.
8. **Response and persistence:** Returns the answer and source references, then stores the conversation in SQLite.

## Project Structure

```text
HMKA/
├── src/
│   ├── api/                 # FastAPI routes and schemas
│   ├── database/            # SQLite models and sessions
│   ├── embedding/           # Embedding model
│   ├── rag/                 # RAG pipeline, prompts, context and LLM
│   ├── retrieval/            # BM25, vector and hybrid retrieval
│   ├── reranking/            # Cross-encoder reranker
│   └── web/                  # Chat page (HTML, CSS, JavaScript)
├── scripts/
│   ├── embedding/            # Embedding-related scripts
│   └── ingestion/            # Data ingestion scripts
├── evaluation/
│   ├── api/                  # API and database tests
│   ├── embedding/            # Embedding evaluation
│   ├── rag/                  # RAG evaluation and filtering tests
│   └── retrieval/            # Retrieval evaluation and tests
├── tests/                    # Automated tests (pytest)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-docker.txt
├── .env.example
├── .gitignore
└── README.md
```

*Note: The structure above summarizes the main components. Keep it consistent with the files actually committed to the repository.*

## Getting Started

### Prerequisites

- Docker Desktop with Docker Compose
- An API key for an OpenAI-compatible LLM provider (default: `https://api.vilao.ai/v1`)
- Internet access for downloading model weights on the first run

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd HMKA
```

Replace `<YOUR_GITHUB_REPOSITORY_URL>` with the actual repository URL.

### 2. Configure Environment Variables

Create a `.env` file from the example:

**PowerShell**

```powershell
Copy-Item .env.example .env
```

Configure the required values in `.env`:

```dotenv
FIRECRAWL_API_KEY=your_firecrawl_key_here
LLM_API_KEY=your_llm_api_key_here
LLM_BASE_URL=https://api.vilao.ai/v1
LLM_MODEL=jpt/gpt-5.6-luna
```

Use your own API key. Never commit `.env` or expose API credentials in source code.

### 3. Prepare the Data and Vector Index

The application expects its processed chunks and vector database to be available under the `data/` directory.

The required artifacts include:

- `data/chunks/chunks.jsonl`
- `data/vector_db/chroma/`

The BM25 index is built from the chunks file during application initialization. The ChromaDB collection must contain embeddings compatible with the configured embedding model.

**Important:** The local data and vector index are not included in the repository. Recreate them with the commands below before starting the application. They need the packages from `requirements.txt`, `FIRECRAWL_API_KEY` in `.env`, and about 525 Firecrawl credits for 500 drugs.

```bash
python scripts/ingestion/collect_urls.py    # data/drug_urls.json
python scripts/ingestion/scrape_drugs.py    # data/raw/
python scripts/ingestion/clean_data.py      # data/processed/
python scripts/ingestion/chunk_data.py      # data/chunks/chunks.jsonl
python scripts/ingestion/check_chunks.py    # quality report
python scripts/embedding/build_vector_db.py # data/vector_db/chroma/
```

The two crawl steps save their progress, so an interrupted run can simply be started again.

### 4. Build and Start the Application

```bash
docker compose build
docker compose up -d
```

Check the container status:

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f hmka-api
```

The first startup may take longer because the application downloads and loads its embedding and reranking models.

### 5. Use the Application

Chat page:

```text
http://localhost:8000/
```

Health check:

```text
http://localhost:8000/health
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

The health endpoint should return:

```json
{
  "status": "ok"
}
```

## API Endpoints

### Health Check

`GET /health`

Checks whether the API is available.

### Chat

`POST /api/v1/chat`

Example request:

```json
{
  "query": "Thành phần hoạt chất của thuốc Techepa là gì?"
}
```

Example response structure:

```json
{
  "conversation_id": "0b9f6c1e-2f0a-4a55-9d3c-6b1f5a7c8e21",
  "answer": "Thành phần hoạt chất của thuốc Techepa là L-Ornithin L-Aspartat.",
  "sources": [
    {
      "drug_name": "Techepa",
      "section": "Thành phần hoạt chất",
      "source_url": "https://thuocbietduoc.com.vn/thuoc-53471/techepa.aspx"
    }
  ]
}
```

The answer above is an illustrative response structure based on a local test. Actual answers and source lists depend on the retrieved context.

To continue a conversation, send the returned `conversation_id` in a subsequent request:

```json
{
  "query": "Thuốc này có những chống chỉ định nào?",
  "conversation_id": "0b9f6c1e-2f0a-4a55-9d3c-6b1f5a7c8e21"
}
```

### Retrieve Conversation History

`GET /api/v1/conversations/{conversation_id}`

Returns the conversation metadata and stored messages. Times are in UTC.

Conversation IDs are random UUIDs. Anyone who has an ID can read that conversation, so treat it as a secret until user accounts are added.

### Delete a Conversation

`DELETE /api/v1/conversations/{conversation_id}`

Deletes the conversation and its messages. Returns `204` with no content.

## Evaluation

HMKA includes evaluation scripts and tests for several components:

- Embedding model comparisons
- BM25 and vector retrieval
- Hybrid retrieval and rank fusion
- Reranker behavior
- Context construction and prompt building
- Out-of-scope query handling
- API and database behavior

Run the automated tests, which need no models, data, or API keys:

```bash
python -m pytest tests
```

Evaluation should distinguish retrieval performance from answer quality and out-of-scope detection.

Report quantitative metrics only alongside the test dataset, evaluation setup, and relevant limitations. A successful example does not establish overall medical accuracy.

## Limitations and Safety

- The quality of answers depends on the coverage and accuracy of the underlying drug information documents.
- Retrieved source references do not independently guarantee that every generated statement is correct.
- Out-of-scope detection and retrieval filtering may produce false positives or false negatives.
- The system is an information retrieval and question-answering prototype, not a clinical decision-support system.
- Responses must not replace advice from qualified healthcare professionals.
- Model downloads and LLM API requests require internet connectivity; LLM API usage may incur costs or quota limits.
- The application has been tested locally with Docker. Public production deployment, authentication, rate limiting, and production-grade monitoring are not implied by the local setup.

## Future Improvements

- Expand automated evaluation with a reviewed question-answer dataset.
- Improve source selection and reduce irrelevant citations.
- Strengthen out-of-scope detection and abstention behavior.
- Add automated integration tests for the full API workflow.
- Introduce production deployment controls, authentication, monitoring, and resource management.

## License and Data Attribution

Add a project license and document the data sources and their applicable usage terms before public release. Do not redistribute third-party drug information unless permitted by the relevant source's terms.

---

**HMKA v1.0.0 — A Vietnamese medication knowledge assistant built with RAG and FastAPI.**