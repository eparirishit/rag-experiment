# 🏗️ Construction RAG Assistant

A Retrieval-Augmented Generation (RAG) system for querying construction project documentation, subcontractor scopes, and project inclusions/exclusions.

## 📋 Features

- **Intelligent Query Routing** - Automatically detects metadata filters from natural language
- **Conversation Memory** - Remembers context for follow-up questions
- **Source Citations** - Shows relevance scores and source documents
- **Streaming Responses** - Real-time response generation
- **Chainlit UI** - Modern chat interface with dark theme

## 🚀 Quick Start

### 1. Installation

```bash
# Clone and setup
cd rag
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configuration

Create a `.env` file:
```env
OPENAI_API_KEY=your-api-key-here
```

### 3. Ingest Data

Place your Excel files in `data/` folder, then:
```bash
python main.py ingest
```

### 4. Run Chat Interface

**Option A: Chainlit (Recommended)**
```bash
chainlit run app.py
```
Opens at `http://localhost:8000`

**Option B: CLI**
```bash
python main.py chat
```

## 📁 Project Structure

```
rag/
├── app.py                  # Chainlit chat interface
├── main.py                 # CLI entry point
├── requirements.txt
├── .env                    # API keys (not in git)
├── data/                   # Excel files to ingest
├── chroma_db/              # Vector database
├── logs/                   # Application logs
└── src/
    ├── config.py           # Settings and configuration
    ├── logging_config.py   # Logging setup
    ├── ingestion/
    │   ├── loader.py       # Excel data loading
    │   └── chunker.py      # Document chunking
    ├── retrieval/
    │   ├── store.py        # ChromaDB operations
    │   └── router.py       # Query analysis
    └── generation/
        ├── chain.py        # RAG chain
        └── prompts.py      # All prompt templates
```

## ⚙️ Configuration

Edit `src/config.py` to customize:

| Setting | Default | Description |
|---------|---------|-------------|
| `LLM_MODEL` | `gpt-4o` | OpenAI model for generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `RETRIEVAL_K` | `10` | Documents to retrieve per query |
| `CHUNK_SIZE_LIMIT` | `3000` | Max tokens per chunk |
| `BATCH_SIZE` | `500` | Ingestion batch size |

### Column Mapping

Customize Excel column names in `COLUMN_MAPPING`:
```python
COLUMN_MAPPING = {
    "project_id": "Project_ID",
    "project_name": "Project Name",
    "subcontractor": "Subcontractor",
    "description": "Description Clean",
    "inclusions": "Inclusions",
    "exclusions": "Exclusions",
}
```

## 🔍 Example Queries

```
"What subcontractors handle metal railings?"
"Tell me about Atlantic Aluminum's scope"
"What are the inclusions for project 20.006?"
"Who handles HVAC on the Chelsea project?"
```

## 🛠️ Development

### Debug Utilities

```bash
# Inspect ChromaDB collection
python -m src.debug_utils inspect

# Test retrieval with filters
python -m src.debug_utils test "metal railings" --filter project_id=101
```

### Logs

Logs are saved to `logs/rag_YYYYMMDD_HHMMSS.log` with:
- Full query details
- Retrieved documents
- Filter extraction results
- Error tracebacks

## 📦 Dependencies

- **LangChain** - RAG framework
- **ChromaDB** - Vector database
- **OpenAI** - Embeddings and LLM
- **Chainlit** - Chat UI
- **Pandas** - Excel processing

