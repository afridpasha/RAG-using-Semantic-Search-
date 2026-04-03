# RAG Semantic Search System

A production-grade **Retrieval-Augmented Generation (RAG)** system with metadata pre-filtering, built with Flask and modern web technologies.

## Features

- 🔍 **Two-Stage Retrieval**: Metadata pre-filtering → ANN semantic search
- 🤖 **AI-Powered Answers**: Supports Google Gemini (FREE), Groq (FREE), or Anthropic Claude
- 📄 **PDF Processing**: Automatic chapter/section detection
- 🎨 **Modern UI**: Beautiful Tailwind CSS interface
- 🔧 **Flexible Filtering**: Page, chapter, section, document filters
- 💬 **Natural Language**: Automatic filter extraction from queries
- 📊 **Source Citations**: Page numbers and relevance scores

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Get Free API Key

**Option A: Google Gemini (Recommended)**
- Go to: https://aistudio.google.com/apikey
- Click "Create API Key"
- Copy the key (starts with `AIza...`)

**Option B: Groq (Fastest)**
- Go to: https://console.groq.com/
- Sign up and get API key (starts with `gsk_...`)
- Run: `pip install groq`

### 3. Configure .env File

Edit `.env` file:

```env
# For Gemini (default)
LLM_PROVIDER=gemini
GEMINI_API_KEY=AIza...your-key-here

# OR for Groq (faster)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_...your-key-here
```

### 4. Start Application

```bash
python app.py
```

OR double-click `start.bat` (Windows)

### 5. Open Browser

Navigate to: http://localhost:5000

## Project Structure

```
RAG using Semantic Search/
├── app.py                    # Main Flask application
├── .env                      # API keys configuration
├── requirements.txt          # Python dependencies
├── start.bat                 # Windows quick start
│
├── backend/                  # Backend modules
│   ├── pdf_processor.py      # PDF parsing & chunking
│   ├── vector_store.py       # ChromaDB wrapper
│   ├── rag_engine.py         # RAG pipeline
│   └── tests.py              # Unit tests
│
└── frontend/                 # Frontend assets
    ├── templates/
    │   └── index.html        # Tailwind CSS UI
    └── static/
        └── app.js            # Frontend JavaScript
```

## Usage

### Web Interface

1. **Upload PDF**: Drag and drop or click to upload
2. **Apply Filters** (optional): Select document, page, chapter, or section
3. **Ask Questions**: Type your question in natural language
4. **View Results**: Get AI-generated answers with source citations

### Example Queries

- "What are the main findings?"
- "Summarize page 5"
- "What does chapter 3 say about methodology?"
- "Explain the results section"
- "On pages 10-15, what is discussed?"

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/ingest` | Upload PDF |
| GET | `/api/documents` | List documents |
| GET | `/api/documents/{id}/info` | Document info |
| GET | `/api/documents/{id}/chapters` | List chapters |
| GET | `/api/documents/{id}/sections` | List sections |
| POST | `/api/query` | Query with filters |
| DELETE | `/api/documents/{id}` | Delete document |

## Configuration

Edit `.env` file:

```env
# LLM Provider (gemini, groq, or anthropic)
LLM_PROVIDER=gemini

# API Keys (set the one you're using)
GEMINI_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here

# Flask Configuration
FLASK_ENV=development
FLASK_DEBUG=True
SECRET_KEY=your_secret_key

# ChromaDB Configuration
CHROMA_DB_PATH=./chroma_db

# Server Configuration
HOST=0.0.0.0
PORT=5000
```

## Testing

Run unit tests:

```bash
cd backend
pytest tests.py -v
```

## Troubleshooting

### "API Key Set: NO"
- Edit `.env` file and add your API key
- Restart the application

### "Failed to process query"
- Check your API key is valid
- Ensure you have internet connection
- Check terminal for error messages

### Upload fails
- Ensure PDF is not encrypted
- Check file size is under 50MB
- Try a different PDF

### No results found
- Remove filters (they might be too restrictive)
- Verify document was uploaded successfully

## Tech Stack

- **Backend**: Flask, ChromaDB, Sentence Transformers
- **LLM**: Google Gemini / Groq / Anthropic Claude
- **Frontend**: HTML5, Tailwind CSS, Vanilla JavaScript
- **PDF Processing**: PyMuPDF (fitz)
- **Vector Store**: ChromaDB (persistent)

## Free API Comparison

| Provider | Speed | Quality | Quota | Signup |
|----------|-------|---------|-------|--------|
| Gemini | Fast | Excellent | 15 req/min | Google account |
| Groq | Very Fast | Good | 30 req/min | Email |
| Anthropic | Fast | Excellent | Pay per use | Credit card |

**Recommendation**: Use Gemini or Groq (both are FREE)

## License

MIT License - Feel free to use for academic or commercial projects.
