# PDF RAG Minibot

A simple yet powerful Retrieval-Augmented Generation (RAG) system that lets you chat with your PDF documents using local AI models via Ollama.

![PDF RAG Minibot Demo](images/pdf-rag-minibot.png)

## Features

- 📄 **PDF Processing**: Extract and chunk text from PDF documents
- 🔍 **Semantic Search**: Use FAISS for fast similarity search
- 🤖 **Local AI**: Powered by Ollama models (llama3.1:8b for generation, nomic-embed-text for embeddings)
- 💬 **Interactive Chat**: Ask questions about your documents and get contextual answers
- 📚 **Source Citations**: Get precise citations with file, page, and chunk references
- ⚡ **Fast Retrieval**: Efficient vector search with overlapping text chunks

## Architecture

The system consists of two main components:

1. **Index Builder** (`build_index.py`): Processes documents and creates searchable embeddings
2. **RAG Chat** (`chat_rag.py`): Interactive chat interface with retrieval and generation

## Installation

### Prerequisites

- Python 3.13+
- [Ollama](https://ollama.ai/) installed and running
- Required Ollama models: `llama3.1:8b` and `nomic-embed-text`

### Setup

1. **Clone/Download the project**
   ```bash
   cd rag-minibot
   ```

2. **Create virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install ollama faiss-cpu pypdf numpy
   ```

4. **Install Ollama models**
   ```bash
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
   ```

## Usage

### 1. Prepare Your Documents

Place your PDF files in the `docs/` directory. Currently configured for:
- `docs/Linux1.pdf`
- `docs/Linux2.pdf`

To use different documents, edit the `DOCS` list in `build_index.py`:

```python
DOCS = ["docs/your-document1.pdf", "docs/your-document2.pdf"]
```

### 2. Build the Index

Process your documents and create the searchable index:

```bash
source venv/bin/activate
python build_index.py
```

This will:
- Extract text from PDFs
- Split into overlapping chunks (1200 chars with 200 char overlap)
- Generate embeddings using `nomic-embed-text`
- Create FAISS index for fast similarity search
- Save everything to `rag_store/` directory

### 3. Start Chatting

Launch the interactive chat interface:

```bash
python chat_rag.py
```

Ask questions about your documents! The system will:
- Find relevant text chunks using semantic search
- Generate contextualized answers using `llama3.1:8b`
- Provide source citations with exact page and chunk references

### Example Interaction

```
Ask: tell me about Character Drivers and Network Interface Cards

=== Answer ===
Based on the provided context, here is an overview of Character Drivers and Network Interface Cards (NICs):

**Character Drivers**
* A character driver is kernel code that sequentially accesses data from a device.
* It captures raw data from devices such as printers, mice, watchdogs, tapes, memory, RTCs, etc. [Linux1.pdf | p.152 | chunk 330]
* They are not suitable for managing data residing on block devices capable of random access, such as hard disks, floppies, or compact discs.
* Char Driver Basics is explained in Chapter 5 of Linux1.pdf.

**Network Interface Cards (NICs)**
* NIC drivers interact with applications without relying on /dev or /sys to communicate with user space. [Linux2.pdf | p.65 | chunk 994]
* They are different from other driver classes.
* Most of the chapter is bus agnostic, but wherever bus specifics are necessary, it assumes PCI.
* The chapter also touches on Asynchronous Transfer Mode (ATM) and ends by pondering performance and throughput.

**Relationship between Character Drivers and NICs**
* Since NIC drivers interact with applications directly without using /dev or /sys, they are similar to character drivers in this aspect.
* However, the focus of NIC drivers is different from character drivers as they manage IP traffic on a LAN.

Note that while there may be some overlap in concepts between character drivers and NICs, they serve distinct purposes.

=== Sources ===
[Linux2.pdf | p.73 | chunk 1010] sim=0.804
[Linux2.pdf | p.65 | chunk 994] sim=0.804
[Linux1.pdf | p.152 | chunk 330] sim=0.775
[Linux1.pdf | p.149 | chunk 325] sim=0.775
[Linux1.pdf | p.14 | chunk 27] sim=0.753
```

## Configuration

### Key Parameters

Edit these constants in the respective files to customize behavior:

**build_index.py:**
```python
DOCS = ["docs/Linux1.pdf", "docs/Linux2.pdf"]  # Documents to process
EMBED_MODEL = 'nomic-embed-text'                # Embedding model
STORE_DIR = 'rag_store'                         # Storage directory
CHUNK_CHARS = 1200                              # Characters per chunk
OVERLAP = 200                                   # Overlap between chunks
```

**chat_rag.py:**
```python
GEN_MODEL = "llama3.1:8b"           # Generation model
EMBED_MODEL = "nomic-embed-text"    # Must match build_index.py
```

### Advanced Options

- **Retrieval Count**: Change `k=5` in `answer()` function to retrieve more/fewer chunks
- **Context Budget**: Modify `max_ctx_chars=5000` to control context window size
- **Chunking Strategy**: Adjust `CHUNK_CHARS` and `OVERLAP` for different document types

## Project Structure

```
rag-minibot/
├── build_index.py          # Document processing and index creation
├── chat_rag.py             # Interactive RAG chat interface
├── docs/                   # Source documents
│   ├── Linux1.pdf
│   └── Linux2.pdf
├── images/                 # Screenshots and assets
│   └── pdf-rag-minibot.png
├── rag_store/              # Generated indices and data
│   ├── index.faiss         # FAISS similarity search index
│   ├── chunks.pkl          # Text chunks
│   └── metas.pkl           # Chunk metadata
├── venv/                   # Python virtual environment
└── README.md
```

## How It Works

### 1. Document Processing
- **Text Extraction**: Uses `pypdf` to extract text from PDF pages
- **Normalization**: Cleans whitespace and formatting
- **Chunking**: Splits text into overlapping segments for better context preservation

### 2. Embedding & Indexing
- **Embeddings**: Converts text chunks to high-dimensional vectors using Ollama's `nomic-embed-text`
- **FAISS Index**: Creates an efficient similarity search index with inner product distance
- **Metadata**: Preserves file, page, and chunk information for citations

### 3. Retrieval & Generation
- **Query Embedding**: Converts user questions to the same vector space
- **Similarity Search**: Finds most relevant chunks using cosine similarity
- **Context Assembly**: Builds prompts with retrieved context and metadata
- **Answer Generation**: Uses `llama3.1:8b` to generate contextual responses
- **Citation**: Provides exact source references for transparency

## Troubleshooting

### Common Issues

1. **"ModuleNotFoundError: No module named 'xxx'"**
   - Ensure virtual environment is activated: `source venv/bin/activate`
   - Verify installation: `pip list | grep xxx`

2. **Ollama connection errors**
   - Start Ollama service: `ollama serve`
   - Verify models are downloaded: `ollama list`

3. **Empty chunks or no results**
   - Check if PDF files exist in `docs/` directory
   - Verify PDFs contain extractable text (not scanned images)

4. **Memory issues with large documents**
   - Reduce `CHUNK_CHARS` and increase `OVERLAP`
   - Process documents in smaller batches

### Performance Tips

- Use smaller chunk sizes for more precise citations
- Increase overlap for better context continuity
- Adjust retrieval count (`k`) based on document complexity
- Consider using GPU-accelerated models for faster processing

## License

This project is open source. Feel free to modify and distribute according to your needs.

## Contributing

Contributions are welcome! Some areas for improvement:

- Support for more document formats (Word, TXT, etc.)
- Web interface for easier interaction
- Advanced chunking strategies
- Integration with other embedding models
- Conversation history and memory

---

Built with ❤️ using Python, Ollama, FAISS, and PyPDF.

## Streamlit Web App

A Streamlit UI is included to upload PDFs per session, index them on-the-fly, and chat with a ChatGPT-like interface that maintains conversation history.

### Run

```bash
source venv/bin/activate
streamlit run app.py
```

### Features
- PDF file uploader (multiple files per session)
- On-the-fly indexing with `nomic-embed-text` embeddings and FAISS
- Chat interface with conversation history and streaming LLM responses
- Source citations shown under an expandable "Sources" panel

### Notes
- Ensure Ollama is running and the required models are available:
  ```bash
  ollama pull llama3.1:8b
  ollama pull nomic-embed-text
  ```
- Uploaded files are processed in-memory for the session and are not saved to disk.
