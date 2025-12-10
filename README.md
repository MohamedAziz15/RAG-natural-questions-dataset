# Multilingual RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system with multilingual support, built for processing the Natural Questions dataset and providing intelligent question-answering capabilities.

## Features

### Phase 1: Dataset Processing & RAG Foundation
- ✅ Dataset acquisition and processing from Kaggle
- ✅ Text preprocessing with BeautifulSoup and regex (URLs, hashtags, mentions removal)
- ✅ Grammar correction using LanguageTool
- ✅ Multiple text chunking strategies (characters, sentences, paragraphs)
- ✅ Metadata enrichment (question types, domains, difficulty levels)
- ✅ Multilingual embeddings using Sentence Transformers
- ✅ FAISS vector database for efficient similarity search
- ✅ Document indexing pipeline with metadata preservation
- ✅ Basic retrieval functionality with configurable top-K results

### Phase 2: Advanced RAG Features
- ✅ Query preprocessing and normalization
- ✅ Multi-turn conversation context support
- ✅ Query expansion techniques
- ✅ Relevance scoring and ranking (BM25 + semantic similarity)
- ✅ LLM integration (Groq/OpenAI) for answer generation
- ✅ Context-aware prompt engineering
- ✅ Response quality filtering and validation
- ✅ Fallback mechanisms for low-confidence answers
- ✅ Intelligent caching strategies (memory + database)
- ✅ Batch processing capabilities
- ✅ Performance monitoring and metrics collection

## Installation

### Prerequisites
- Python 3.12+
- pip or uv package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd RAG-Kaggle-Digitised-assesment
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your API keys
```

4. Initialize the database:
```python
from src.database import init_db
init_db()
```

## Usage

### 1. Download Dataset

Download the Natural Questions dataset from Kaggle:

```bash
python scripts/download_dataset.py
```

Or manually download from: https://www.kaggle.com/datasets/frankossai/natural-questions-dataset

### 2. Process Dataset

Process and optionally index the dataset:

```bash
# Process only (saves to JSON)
python scripts/process_dataset.py --input data/Natural-Questions-Base.csv

# Process and index
python scripts/process_dataset.py --input data/Natural-Questions-Base.csv --index

# Process with options
python scripts/process_dataset.py \
    --input data/Natural-Questions-Base.csv \
    --max-rows 1000 \
    --question-col question \
    --answer-col answer \
    --index \
    --index-path ./data/faiss_index
```

### 3. Start API Server

Start the FastAPI server:

```bash
python -m src.api
```

Or using uvicorn directly:

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`

### 4. Use the API

#### Single Query
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the capital of France?",
    "k": 5,
    "generate_answer": true
  }'
```

#### Conversation Query
```bash
curl -X POST "http://localhost:8000/query/conversation" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Tell me more about that",
    "history": [
      {"role": "user", "content": "What is machine learning?"},
      {"role": "assistant", "content": "Machine learning is..."}
    ]
  }'
```

#### Batch Query
```bash
curl -X POST "http://localhost:8000/query/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "queries": ["What is AI?", "What is NLP?"],
    "k": 3
  }'
```

#### Index Dataset via API
```bash
curl -X POST "http://localhost:8000/index/dataset" \
  -H "Content-Type: application/json" \
  -d '{
    "filepath": "data/Natural-Questions-Base.csv",
    "question_col": "question",
    "answer_col": "answer",
    "max_rows": 1000
  }'
```

#### Get Index Statistics
```bash
curl "http://localhost:8000/index/stats"
```

## API Endpoints

### Query Endpoints
- `POST /query` - Single query with optional filters
- `POST /query/conversation` - Query with conversation context
- `POST /query/batch` - Batch query processing

### Document Management
- `POST /documents` - Add a single document to index
- `POST /index/dataset` - Index dataset from file
- `GET /index/stats` - Get indexing statistics

### Utilities
- `GET /` - Root endpoint
- `GET /health` - Health check
- `GET /queries/history` - Query history
- `POST /cache/clear` - Clear cache

## Configuration

Configuration is managed through `src/config.py` and environment variables. Key settings:

- **Database**: `DATABASE_URL` (default: SQLite)
- **Embeddings**: `EMBEDDING_MODEL` (default: multilingual-MiniLM)
- **LLM**: `LLM_PROVIDER`, `LLM_MODEL`, API keys
- **Retrieval**: `TOP_K`, `RETRIEVAL_SCORE_THRESHOLD`
- **Caching**: `CACHE_ENABLED`, `CACHE_TTL`

## Project Structure

```
.
├── src/
│   ├── api.py                 # FastAPI application
│   ├── config.py              # Configuration management
│   ├── database.py            # Database models and session
│   ├── preprocessing.py       # Text preprocessing
│   ├── chunking.py            # Text chunking strategies
│   ├── embeddings.py          # Multilingual embeddings
│   ├── vector_store.py        # FAISS vector store
│   ├── dataset_processor.py   # Dataset processing
│   ├── indexing.py            # Document indexing pipeline
│   ├── retrieval.py           # Retrieval functionality
│   ├── query_processing.py    # Query processing and expansion
│   ├── llm_integration.py     # LLM client integration
│   ├── response_quality.py    # Quality filtering
│   ├── caching.py             # Caching strategies
│   └── rag_system.py          # Complete RAG system
├── scripts/
│   ├── download_dataset.py    # Download Kaggle dataset
│   └── process_dataset.py     # Process and index dataset
├── data/                      # Data directory
├── requirements.txt           # Python dependencies
├── .env.example              # Environment variables template
└── README.md                 # This file
```

## Architecture

### Components

1. **Preprocessing**: Cleans text, removes web elements, corrects grammar
2. **Chunking**: Splits documents into optimal chunks for retrieval
3. **Embeddings**: Generates multilingual embeddings using Sentence Transformers
4. **Vector Store**: FAISS-based efficient similarity search
5. **Retrieval**: Retrieves relevant documents with ranking
6. **Query Processing**: Normalizes, expands, and enhances queries
7. **LLM Integration**: Generates answers using Groq/OpenAI
8. **Quality Filtering**: Validates and filters responses
9. **Caching**: Intelligent caching for performance

### Data Flow

1. Dataset → Preprocessing → Chunking → Embeddings → Vector Store
2. Query → Processing → Retrieval → LLM → Quality Check → Response

## Performance Optimization

- **Batch Processing**: Process multiple queries/documents in batches
- **Caching**: Two-tier caching (memory + database) with TTL
- **Efficient Embeddings**: Batch encoding with configurable batch sizes
- **FAISS Index**: Fast similarity search with L2/cosine metrics
- **Async API**: FastAPI with async support for concurrent requests

## Evaluation

The system includes evaluation capabilities:
- Confidence scoring for responses
- Relevance scoring (semantic + BM25)
- Response quality validation
- Performance metrics collection

## Troubleshooting

### Common Issues

1. **LanguageTool not working**: Install Java runtime for LanguageTool
2. **FAISS errors**: Ensure faiss-cpu is installed correctly
3. **LLM API errors**: Check API keys in .env file
4. **Memory issues**: Reduce batch_size or max_rows when processing

### Logs

Check logs for detailed error messages. Logging is configured in `src/api.py`.

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

## Acknowledgments

- Natural Questions dataset from Kaggle
- Sentence Transformers for embeddings
- FAISS for vector search
- FastAPI for the API framework
