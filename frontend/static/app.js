/**
 * app.js
 * Frontend JavaScript for RAG Semantic Search System
 */

// ─── Global State ─────────────────────────────────────────────────────────────

let currentDocuments = [];
let currentFilters = {};

// ─── Initialization ───────────────────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    initializeApp();
    setupEventListeners();
    checkHealth();
    refreshDocuments();
});

function initializeApp() {
    console.log('🚀 RAG Semantic Search initialized');
}

// ─── Event Listeners ──────────────────────────────────────────────────────────

function setupEventListeners() {
    // File upload
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('border-purple-500', 'bg-purple-50');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('border-purple-500', 'bg-purple-50');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('border-purple-500', 'bg-purple-50');
        const file = e.dataTransfer.files[0];
        if (file && file.type === 'application/pdf') {
            handleFileUpload(file);
        } else {
            showToast('Please upload a PDF file', 'error');
        }
    });
    
    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            handleFileUpload(file);
        }
    });
    
    // Query form
    document.getElementById('queryForm').addEventListener('submit', (e) => {
        e.preventDefault();
        handleQuery();
    });
    
    // Filter changes
    document.getElementById('filterDoc').addEventListener('change', updateActiveFilters);
    document.getElementById('filterPage').addEventListener('input', updateActiveFilters);
    document.getElementById('filterPageStart').addEventListener('input', updateActiveFilters);
    document.getElementById('filterPageEnd').addEventListener('input', updateActiveFilters);
    document.getElementById('filterChapter').addEventListener('change', updateActiveFilters);
    document.getElementById('filterSection').addEventListener('change', updateActiveFilters);
    
    // Document selection updates chapters/sections
    document.getElementById('filterDoc').addEventListener('change', (e) => {
        const docId = e.target.value;
        if (docId) {
            loadDocumentMetadata(docId);
        } else {
            document.getElementById('filterChapter').innerHTML = '<option value="">All Chapters</option>';
            document.getElementById('filterSection').innerHTML = '<option value="">All Sections</option>';
        }
    });
}

// ─── API Calls ────────────────────────────────────────────────────────────────

async function checkHealth() {
    try {
        const response = await fetch('/api/health');
        const data = await response.json();
        
        document.getElementById('chunkCount').textContent = data.chunks_in_store;
        
        const indicator = document.getElementById('statusIndicator');
        if (data.status === 'ok') {
            indicator.innerHTML = `
                <div class="w-2 h-2 bg-green-500 rounded-full pulse-dot"></div>
                <span class="text-sm font-medium">Online</span>
            `;
        }
        
        if (!data.api_key_set) {
            showToast('⚠️ API key not set. Query functionality will not work.', 'warning');
        }
    } catch (error) {
        console.error('Health check failed:', error);
        const indicator = document.getElementById('statusIndicator');
        indicator.innerHTML = `
            <div class="w-2 h-2 bg-red-500 rounded-full"></div>
            <span class="text-sm font-medium">Offline</span>
        `;
    }
}

async function handleFileUpload(file) {
    const formData = new FormData();
    formData.append('file', file);
    
    const progressDiv = document.getElementById('uploadProgress');
    const progressBar = document.getElementById('progressBar');
    const uploadPercent = document.getElementById('uploadPercent');
    
    progressDiv.classList.remove('hidden');
    progressBar.style.width = '0%';
    
    try {
        // Simulate progress
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += 10;
            if (progress <= 90) {
                progressBar.style.width = progress + '%';
                uploadPercent.textContent = progress + '%';
            }
        }, 200);
        
        const response = await fetch('/api/ingest', {
            method: 'POST',
            body: formData
        });
        
        clearInterval(progressInterval);
        progressBar.style.width = '100%';
        uploadPercent.textContent = '100%';
        
        const data = await response.json();
        
        if (response.ok && data.success) {
            showToast(`✅ Successfully indexed ${data.chunks_added} chunks from ${data.pages} pages`, 'success');
            setTimeout(() => {
                progressDiv.classList.add('hidden');
                refreshDocuments();
                checkHealth();
            }, 1000);
        } else {
            throw new Error(data.error || 'Upload failed');
        }
    } catch (error) {
        console.error('Upload error:', error);
        showToast('❌ Upload failed: ' + error.message, 'error');
        progressDiv.classList.add('hidden');
    }
}

async function refreshDocuments() {
    try {
        const response = await fetch('/api/documents');
        const data = await response.json();
        
        currentDocuments = data.documents || [];
        
        const docsList = document.getElementById('documentsList');
        const filterDoc = document.getElementById('filterDoc');
        
        if (currentDocuments.length === 0) {
            docsList.innerHTML = '<p class="text-gray-400 text-sm text-center py-8">No documents yet</p>';
            filterDoc.innerHTML = '<option value="">All Documents</option>';
            return;
        }
        
        // Update documents list
        docsList.innerHTML = currentDocuments.map(doc => `
            <div class="flex items-center justify-between p-3 bg-gray-50 rounded-lg hover:bg-gray-100 transition-colors">
                <div class="flex items-center space-x-3 flex-1">
                    <i class="fas fa-file-pdf text-red-500"></i>
                    <span class="text-sm font-medium text-gray-700 truncate">${doc}</span>
                </div>
                <div class="flex items-center space-x-2">
                    <button onclick="viewDocumentInfo('${doc}')" class="text-purple-600 hover:text-purple-800 transition-colors" title="View Info">
                        <i class="fas fa-info-circle"></i>
                    </button>
                    <button onclick="deleteDocument('${doc}')" class="text-red-600 hover:text-red-800 transition-colors" title="Delete">
                        <i class="fas fa-trash"></i>
                    </button>
                </div>
            </div>
        `).join('');
        
        // Update filter dropdown
        filterDoc.innerHTML = '<option value="">All Documents</option>' + 
            currentDocuments.map(doc => `<option value="${doc}">${doc}</option>`).join('');
        
    } catch (error) {
        console.error('Failed to refresh documents:', error);
    }
}

async function loadDocumentMetadata(docId) {
    try {
        const [chaptersRes, sectionsRes] = await Promise.all([
            fetch(`/api/documents/${docId}/chapters`),
            fetch(`/api/documents/${docId}/sections`)
        ]);
        
        const chaptersData = await chaptersRes.json();
        const sectionsData = await sectionsRes.json();
        
        const filterChapter = document.getElementById('filterChapter');
        const filterSection = document.getElementById('filterSection');
        
        filterChapter.innerHTML = '<option value="">All Chapters</option>' +
            (chaptersData.chapters || []).map(ch => `<option value="${ch}">${ch}</option>`).join('');
        
        filterSection.innerHTML = '<option value="">All Sections</option>' +
            (sectionsData.sections || []).map(sec => `<option value="${sec}">${sec}</option>`).join('');
        
    } catch (error) {
        console.error('Failed to load metadata:', error);
    }
}

async function viewDocumentInfo(docId) {
    try {
        const response = await fetch(`/api/documents/${docId}/info`);
        const data = await response.json();
        
        const info = `
            <div class="space-y-2">
                <p><strong>Document:</strong> ${data.doc_id}</p>
                <p><strong>Pages:</strong> ${data.page_range[0]} - ${data.page_range[1]}</p>
                <p><strong>Chunks:</strong> ${data.chunk_count}</p>
                <p><strong>Chapters:</strong> ${data.chapters.length}</p>
                <p><strong>Sections:</strong> ${data.sections.length}</p>
            </div>
        `;
        
        addSystemMessage(info);
    } catch (error) {
        console.error('Failed to get document info:', error);
        showToast('Failed to load document info', 'error');
    }
}

async function deleteDocument(docId) {
    if (!confirm(`Are you sure you want to delete "${docId}"?`)) {
        return;
    }
    
    try {
        const response = await fetch(`/api/documents/${docId}`, {
            method: 'DELETE'
        });
        
        const data = await response.json();
        
        if (response.ok && data.success) {
            showToast(`✅ Deleted ${data.chunks_removed} chunks`, 'success');
            refreshDocuments();
            checkHealth();
        } else {
            throw new Error(data.error || 'Delete failed');
        }
    } catch (error) {
        console.error('Delete error:', error);
        showToast('❌ Delete failed: ' + error.message, 'error');
    }
}

async function handleQuery() {
    const queryInput = document.getElementById('queryInput');
    const query = queryInput.value.trim();
    
    if (!query) {
        showToast('Please enter a question', 'warning');
        return;
    }
    
    // Build query payload
    const payload = {
        query: query,
        top_k: parseInt(document.getElementById('filterTopK').value) || 5
    };
    
    const docId = document.getElementById('filterDoc').value;
    const page = document.getElementById('filterPage').value;
    const pageStart = document.getElementById('filterPageStart').value;
    const pageEnd = document.getElementById('filterPageEnd').value;
    const chapter = document.getElementById('filterChapter').value;
    const section = document.getElementById('filterSection').value;
    
    if (docId) payload.doc_id = docId;
    if (page) payload.page_number = parseInt(page);
    if (pageStart) payload.page_range_start = parseInt(pageStart);
    if (pageEnd) payload.page_range_end = parseInt(pageEnd);
    if (chapter) payload.chapter_title = chapter;
    if (section) payload.section_title = section;
    
    // Add user message
    addUserMessage(query);
    queryInput.value = '';
    
    // Show loading
    const loadingId = addLoadingMessage();
    
    try {
        const response = await fetch('/api/query', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        });
        
        const data = await response.json();
        
        // Remove loading
        removeMessage(loadingId);
        
        if (response.ok) {
            addAssistantMessage(data);
        } else {
            throw new Error(data.error || 'Query failed');
        }
    } catch (error) {
        console.error('Query error:', error);
        removeMessage(loadingId);
        addErrorMessage('Failed to process query: ' + error.message);
    }
}

// ─── UI Updates ───────────────────────────────────────────────────────────────

function updateActiveFilters() {
    const filters = {};
    
    const docId = document.getElementById('filterDoc').value;
    const page = document.getElementById('filterPage').value;
    const pageStart = document.getElementById('filterPageStart').value;
    const pageEnd = document.getElementById('filterPageEnd').value;
    const chapter = document.getElementById('filterChapter').value;
    const section = document.getElementById('filterSection').value;
    
    if (docId) filters.document = docId;
    if (page) filters.page = page;
    if (pageStart || pageEnd) filters.pageRange = `${pageStart || '?'}-${pageEnd || '?'}`;
    if (chapter) filters.chapter = chapter;
    if (section) filters.section = section;
    
    currentFilters = filters;
    
    const activeFiltersDiv = document.getElementById('activeFilters');
    
    if (Object.keys(filters).length === 0) {
        activeFiltersDiv.classList.add('hidden');
        return;
    }
    
    activeFiltersDiv.classList.remove('hidden');
    activeFiltersDiv.innerHTML = Object.entries(filters).map(([key, value]) => `
        <span class="filter-badge inline-flex items-center space-x-2 bg-purple-100 text-purple-700 px-3 py-1 rounded-full text-sm font-medium">
            <i class="fas fa-filter text-xs"></i>
            <span>${key}: ${value}</span>
        </span>
    `).join('');
}

function clearFilters() {
    document.getElementById('filterDoc').value = '';
    document.getElementById('filterPage').value = '';
    document.getElementById('filterPageStart').value = '';
    document.getElementById('filterPageEnd').value = '';
    document.getElementById('filterChapter').innerHTML = '<option value="">All Chapters</option>';
    document.getElementById('filterSection').innerHTML = '<option value="">All Sections</option>';
    document.getElementById('filterTopK').value = '5';
    updateActiveFilters();
    showToast('Filters cleared', 'info');
}

// ─── Chat Messages ────────────────────────────────────────────────────────────

function addUserMessage(text) {
    const chatMessages = document.getElementById('chatMessages');
    const messageId = 'msg-' + Date.now();
    
    const messageHTML = `
        <div id="${messageId}" class="chat-message flex justify-end">
            <div class="bg-purple-600 text-white rounded-2xl rounded-tr-sm px-6 py-4 max-w-2xl shadow-lg">
                <p class="text-sm leading-relaxed">${escapeHtml(text)}</p>
            </div>
        </div>
    `;
    
    chatMessages.innerHTML += messageHTML;
    scrollToBottom();
}

function addAssistantMessage(data) {
    const chatMessages = document.getElementById('chatMessages');
    const messageId = 'msg-' + Date.now();
    
    const sourcesHTML = data.sources && data.sources.length > 0 ? `
        <div class="mt-4 space-y-2">
            <p class="text-xs font-semibold text-gray-500 uppercase tracking-wide">Sources (${data.sources.length})</p>
            ${data.sources.map((source, idx) => `
                <div class="source-card bg-gray-50 rounded-lg p-3 border border-gray-200">
                    <div class="flex items-start justify-between mb-2">
                        <span class="text-xs font-bold text-purple-600">[${idx + 1}] Page ${source.page}</span>
                        <span class="text-xs bg-purple-100 text-purple-700 px-2 py-1 rounded-full">Score: ${source.score.toFixed(3)}</span>
                    </div>
                    ${source.chapter ? `<p class="text-xs text-gray-600 mb-1"><i class="fas fa-book mr-1"></i>${source.chapter}</p>` : ''}
                    ${source.section ? `<p class="text-xs text-gray-600 mb-2"><i class="fas fa-bookmark mr-1"></i>${source.section}</p>` : ''}
                    <p class="text-xs text-gray-700 leading-relaxed">${escapeHtml(source.snippet)}</p>
                </div>
            `).join('')}
        </div>
    ` : '';
    
    const filtersHTML = data.filters_applied && Object.keys(data.filters_applied).length > 0 ? `
        <div class="mt-3 flex flex-wrap gap-2">
            ${Object.entries(data.filters_applied).map(([key, value]) => `
                <span class="text-xs bg-blue-50 text-blue-700 px-2 py-1 rounded-full">
                    ${key}: ${Array.isArray(value) ? value.join('-') : value}
                </span>
            `).join('')}
        </div>
    ` : '';
    
    const messageHTML = `
        <div id="${messageId}" class="chat-message flex justify-start">
            <div class="bg-white border border-gray-200 rounded-2xl rounded-tl-sm px-6 py-4 max-w-3xl shadow-lg">
                <div class="flex items-center space-x-2 mb-3">
                    <div class="bg-purple-100 p-2 rounded-lg">
                        <i class="fas fa-robot text-purple-600"></i>
                    </div>
                    <span class="font-semibold text-gray-800">AI Assistant</span>
                </div>
                <div class="prose prose-sm max-w-none">
                    <p class="text-gray-800 leading-relaxed whitespace-pre-wrap">${escapeHtml(data.answer)}</p>
                </div>
                ${filtersHTML}
                ${sourcesHTML}
            </div>
        </div>
    `;
    
    chatMessages.innerHTML += messageHTML;
    scrollToBottom();
}

function addSystemMessage(html) {
    const chatMessages = document.getElementById('chatMessages');
    const messageId = 'msg-' + Date.now();
    
    const messageHTML = `
        <div id="${messageId}" class="chat-message">
            <div class="bg-blue-50 border border-blue-200 rounded-xl px-4 py-3 max-w-2xl mx-auto">
                <div class="flex items-start space-x-3">
                    <i class="fas fa-info-circle text-blue-600 mt-1"></i>
                    <div class="text-sm text-blue-800">${html}</div>
                </div>
            </div>
        </div>
    `;
    
    chatMessages.innerHTML += messageHTML;
    scrollToBottom();
}

function addLoadingMessage() {
    const chatMessages = document.getElementById('chatMessages');
    const messageId = 'msg-loading-' + Date.now();
    
    const messageHTML = `
        <div id="${messageId}" class="chat-message flex justify-start">
            <div class="bg-white border border-gray-200 rounded-2xl rounded-tl-sm px-6 py-4 shadow-lg">
                <div class="flex items-center space-x-3">
                    <div class="loading-spinner"></div>
                    <span class="text-gray-600 text-sm">Thinking...</span>
                </div>
            </div>
        </div>
    `;
    
    chatMessages.innerHTML += messageHTML;
    scrollToBottom();
    
    return messageId;
}

function addErrorMessage(text) {
    const chatMessages = document.getElementById('chatMessages');
    const messageId = 'msg-' + Date.now();
    
    const messageHTML = `
        <div id="${messageId}" class="chat-message">
            <div class="bg-red-50 border border-red-200 rounded-xl px-4 py-3 max-w-2xl mx-auto">
                <div class="flex items-start space-x-3">
                    <i class="fas fa-exclamation-circle text-red-600 mt-1"></i>
                    <div class="text-sm text-red-800">${escapeHtml(text)}</div>
                </div>
            </div>
        </div>
    `;
    
    chatMessages.innerHTML += messageHTML;
    scrollToBottom();
}

function removeMessage(messageId) {
    const message = document.getElementById(messageId);
    if (message) {
        message.remove();
    }
}

function scrollToBottom() {
    const chatMessages = document.getElementById('chatMessages');
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// ─── Utilities ────────────────────────────────────────────────────────────────

function showToast(message, type = 'info') {
    const toast = document.getElementById('toast');
    const toastMessage = document.getElementById('toastMessage');
    
    toastMessage.textContent = message;
    toast.classList.remove('hidden');
    
    setTimeout(() => {
        toast.classList.add('hidden');
    }, 4000);
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}
