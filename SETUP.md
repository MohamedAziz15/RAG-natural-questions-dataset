# Setup Guide

## Prerequisites

1. **Python 3.12+** - Ensure Python is installed
2. **Java Runtime** - Required for LanguageTool grammar checking
3. **API Keys** - Get API keys for LLM providers (Groq or OpenAI)

## Step-by-Step Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy the example environment file and edit it:

```bash
cp env.example .env
```

Edit `.env` and add your API keys:
- `GROQ_API_KEY` - Get from https://console.groq.com/
- `OPENAI_API_KEY` - Get from https://platform.openai.com/ (optional)

### 3. Initialize Database

Run the quick start script to initialize the database:

```bash
python scripts/quick_start.py
```

Or manually:

```python
from src.database import init_db
init_db()
```

### 4. Download Dataset (Optional)

Download the Natural Questions dataset:

```bash
python scripts/download_dataset.py
```

Or manually download from: https://www.kaggle.com/datasets/frankossai/natural-questions-dataset

Place the CSV file in the `data/` directory.

### 5. Process and Index Dataset

Process the dataset and create the vector index:

```bash
# Process first 1000 rows (for testing)
python scripts/process_dataset.py \
    --input data/Natural-Questions-Base.csv \
    --max-rows 1000 \
    --index

# Process full dataset (may take time)
python scripts/process_dataset.py \
    --input data/Natural-Questions-Base.csv \
    --index
```

### 6. Start the API Server

Start the FastAPI server:

```bash
python -m src.api
```

Or:

```bash
python main.py --mode api
```

The API will be available at `http://localhost:8000`

### 7. Test the System

Visit `http://localhost:8000/docs` for interactive API documentation.

Or test with curl:

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is machine learning?", "k": 5}'
```

## Troubleshooting

### LanguageTool Issues

If LanguageTool fails to initialize:
- Ensure Java is installed: `java -version`
- On Windows, download from: https://www.java.com/
- Grammar correction will be disabled but system will still work

### FAISS Installation Issues

If FAISS installation fails:
- Try: `pip install faiss-cpu --no-cache-dir`
- For GPU support: `pip install faiss-gpu` (requires CUDA)

### Memory Issues

If you run out of memory:
- Reduce `max_rows` when processing dataset
- Reduce `batch_size` in config
- Use smaller embedding model

### API Key Issues

If LLM calls fail:
- Verify API key is set in `.env`
- Check API key is valid and has credits
- System will work without LLM (retrieval only)

## Configuration Options

Edit `src/config.py` or set environment variables:

- `DATABASE_URL` - Database connection string
- `EMBEDDING_MODEL` - Sentence Transformer model
- `LLM_PROVIDER` - 'groq' or 'openai'
- `TOP_K` - Number of documents to retrieve
- `CACHE_ENABLED` - Enable/disable caching

## Next Steps

1. Process your dataset
2. Test queries via API
3. Integrate with your application
4. Monitor performance metrics

## Support

Check logs for detailed error messages. Logging is configured in `src/api.py`.



