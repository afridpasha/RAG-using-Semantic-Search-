"""
app.py
------
Main Flask application that serves the RAG system.
Combines frontend (HTML/CSS/JS) and backend (REST API) in a single server.

Run with: python app.py
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add backend to path
backend_path = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_path))

from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
import tempfile
import shutil

from pdf_processor import PDFProcessor
from vector_store import VectorStore
from rag_engine import RAGEngine

# ─── Flask App Setup ──────────────────────────────────────────────────────────

app = Flask(
    __name__,
    template_folder='frontend/templates',
    static_folder='frontend/static'
)

# Configuration
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-key')
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()

CORS(app)

# ─── Initialize RAG Components ────────────────────────────────────────────────

CHROMA_DB_PATH = os.getenv('CHROMA_DB_PATH', './chroma_db')
store = VectorStore(persist_dir=CHROMA_DB_PATH)
engine = RAGEngine(vector_store=store, top_k=5)
processor = PDFProcessor(chunk_size=150, overlap=30)

# ─── Frontend Routes ──────────────────────────────────────────────────────────

@app.route('/')
def index():
    """Serve the main frontend page."""
    return render_template('index.html')

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files."""
    return send_from_directory('frontend/static', filename)

# ─── API Routes ───────────────────────────────────────────────────────────────

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    # Check which LLM provider is configured
    llm_provider = os.getenv('LLM_PROVIDER', 'gemini').lower()
    api_key_set = False
    
    if llm_provider == 'gemini':
        api_key_set = bool(os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY'))
    elif llm_provider == 'groq':
        api_key_set = bool(os.getenv('GROQ_API_KEY'))
    elif llm_provider == 'anthropic':
        api_key_set = bool(os.getenv('ANTHROPIC_API_KEY'))
    
    return jsonify({
        'status': 'ok',
        'chunks_in_store': store.count(),
        'api_key_set': api_key_set,
        'llm_provider': llm_provider
    })

@app.route('/api/ingest', methods=['POST'])
def ingest_pdf():
    """Upload and index a PDF file."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are accepted'}), 400
    
    # Save temporarily
    filename = secure_filename(file.filename)
    temp_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(temp_path)
    
    try:
        # Process PDF
        chunks = processor.process(temp_path)
        if not chunks:
            return jsonify({'error': 'Could not extract text from PDF'}), 422
        
        # Override doc_id with filename stem
        doc_id = Path(filename).stem
        for i, c in enumerate(chunks):
            c.doc_id = doc_id
            c.chunk_id = f"{doc_id}_p{c.page_number}_c{i}"
            c.metadata['doc_id'] = doc_id
        
        # Index chunks
        added = store.add_chunks(chunks)
        chapters = store.list_chapters(doc_id=doc_id)
        pages = max(c.page_number for c in chunks)
        
        return jsonify({
            'success': True,
            'doc_id': doc_id,
            'chunks_added': added,
            'pages': pages,
            'chapters': chapters
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
    finally:
        # Cleanup
        if os.path.exists(temp_path):
            os.unlink(temp_path)

@app.route('/api/documents', methods=['GET'])
def list_documents():
    """List all indexed documents."""
    try:
        docs = store.list_documents()
        return jsonify({'documents': docs})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/documents/<doc_id>/info', methods=['GET'])
def document_info(doc_id):
    """Get detailed information about a document."""
    try:
        docs = store.list_documents()
        if doc_id not in docs:
            return jsonify({'error': f'Document "{doc_id}" not found'}), 404
        
        page_range = store.page_range_for_doc(doc_id)
        chapters = store.list_chapters(doc_id=doc_id)
        sections = store.list_sections(doc_id=doc_id)
        
        # Get chunk count without using 'ids'
        raw = store._collection.get(
            where={'doc_id': {'$eq': doc_id}},
            include=['metadatas']
        )
        
        return jsonify({
            'doc_id': doc_id,
            'page_range': page_range,
            'chapters': chapters,
            'sections': sections,
            'chunk_count': len(raw['metadatas'])
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/documents/<doc_id>/chapters', methods=['GET'])
def list_chapters(doc_id):
    """List chapters in a document."""
    try:
        chapters = store.list_chapters(doc_id=doc_id)
        return jsonify({'chapters': chapters})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/documents/<doc_id>/sections', methods=['GET'])
def list_sections(doc_id):
    """List sections in a document."""
    try:
        chapter = request.args.get('chapter')
        sections = store.list_sections(doc_id=doc_id, chapter=chapter)
        return jsonify({'sections': sections})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/query', methods=['POST'])
def query():
    """Execute a filtered semantic search query."""
    try:
        data = request.get_json()
        
        if not data or 'query' not in data:
            return jsonify({'error': 'Query is required'}), 400
        
        # Extract parameters
        user_query = data['query']
        doc_id = data.get('doc_id')
        page_number = data.get('page_number')
        chapter_title = data.get('chapter_title')
        section_title = data.get('section_title')
        top_k = data.get('top_k', 5)
        
        # Handle page range
        page_range = None
        if data.get('page_range_start') or data.get('page_range_end'):
            start = data.get('page_range_start', 1)
            end = data.get('page_range_end', 9999)
            page_range = (start, end)
        
        # Execute query
        result = engine.query(
            user_query=user_query,
            doc_id=doc_id,
            page_number=page_number,
            page_range=page_range,
            chapter_title=chapter_title,
            section_title=section_title,
            top_k=top_k
        )
        
        return jsonify(result.to_dict())
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/documents/<doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    """Delete a document from the index."""
    try:
        docs = store.list_documents()
        if doc_id not in docs:
            return jsonify({'error': f'Document "{doc_id}" not found'}), 404
        
        # Get all documents with this doc_id and delete by metadata
        # Since we can't use 'ids', we'll delete by where clause
        try:
            # Try to delete using where clause (newer ChromaDB)
            store._collection.delete(
                where={'doc_id': {'$eq': doc_id}}
            )
            chunks_removed = "all"
        except:
            # Fallback: get metadatas and count
            raw = store._collection.get(
                where={'doc_id': {'$eq': doc_id}},
                include=['metadatas']
            )
            chunks_removed = len(raw['metadatas'])
            # Delete using where clause
            store._collection.delete(
                where={'doc_id': {'$eq': doc_id}}
            )
        
        return jsonify({
            'success': True,
            'doc_id': doc_id,
            'chunks_removed': chunks_removed
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ─── Error Handlers ───────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # Check for API key based on provider
    llm_provider = os.getenv('LLM_PROVIDER', 'gemini').lower()
    api_key_set = False
    api_key_name = ''
    
    if llm_provider == 'gemini':
        api_key_set = bool(os.getenv('GEMINI_API_KEY') or os.getenv('GOOGLE_API_KEY'))
        api_key_name = 'GEMINI_API_KEY'
    elif llm_provider == 'groq':
        api_key_set = bool(os.getenv('GROQ_API_KEY'))
        api_key_name = 'GROQ_API_KEY'
    elif llm_provider == 'anthropic':
        api_key_set = bool(os.getenv('ANTHROPIC_API_KEY'))
        api_key_name = 'ANTHROPIC_API_KEY'
    
    if not api_key_set:
        print(f"\n[WARNING] {api_key_name} not set in .env file!")
        print(f"   Provider: {llm_provider}")
        print("   The query endpoint will not work without it.")
        print("   See API_KEY_FIX.txt for instructions.\n")
    
    # Get configuration
    host = os.getenv('HOST', '0.0.0.0')
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    
    print("\n" + "="*60)
    print("  RAG Semantic Search System")
    print("="*60)
    print(f"  LLM Provider: {llm_provider.upper()}")
    print(f"  API Key Set: {'YES' if api_key_set else 'NO'}")
    print(f"  Frontend: http://localhost:{port}")
    print(f"  API Health: http://localhost:{port}/api/health")
    print(f"  Chunks in store: {store.count()}")
    print("="*60 + "\n")
    
    app.run(host=host, port=port, debug=debug)
