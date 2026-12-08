# CHAT-DOCUMENT-RAG

A local, Streamlit-based Retrieval-Augmented Generation (RAG) chatbot for asking questions across uploaded documents. It extracts text, creates a FAISS search index, retrieves relevant passages, and generates answers using a locally running Llama 3.1 model through Ollama.

## Features

- Upload multiple documents and search across them.
- Supported formats: PDF, DOCX, TXT, Markdown, CSV, Excel (`.xlsx`, `.xls`), and PowerPoint (`.pptx`).
- Extract PDF text page by page.
- Preserve source filenames and available page, sheet, or slide metadata.
- Split text into overlapping chunks.
- Use Hugging Face sentence embeddings and FAISS for semantic search.
- Combine vector similarity with keyword-based retrieval.
- Generate answers using Ollama and Llama 3.1.
- Display retrieved source excerpts to help verify answers.
- List question-like text directly from extracted document chunks.
- Display indexing and answer timing information.

## How It Works

1. Upload one or more documents through the Streamlit interface.
2. Extract text and source metadata from each supported file.
3. Split extracted text into overlapping chunks.
4. Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
5. Create a FAISS vector index.
6. Retrieve relevant passages using vector similarity and keyword matching.
7. For ordinary questions, send the retrieved context to Llama 3.1 through Ollama.
8. Display the answer and source excerpts.

Question-listing requests use direct text scanning rather than relying entirely on the language model. This is a heuristic and may miss questions without recognizable punctuation or wording.

## Technology Stack

- Python
- Streamlit
- LangChain
- FAISS
- Hugging Face Sentence Transformers
- Ollama
- Llama 3.1
- pypdf
- pandas and openpyxl
- python-docx
- python-pptx

## Requirements

- Python 3.10 or newer recommended
- Ollama installed and running locally
- The `llama3.1:latest` model downloaded
- Sufficient memory and CPU/GPU resources for model inference and embedding generation

This version is designed for local use. A hosted deployment must provide a compatible way for the application to access an LLM runtime.

## Setup on Windows

### 1. Open the project folder

```powershell
cd C:\Users\akhil\CHAT-DOCUMENT-RAG
```

### 2. Create and activate a virtual environment

If your existing virtual environment works:

```powershell
.\venv\Scripts\Activate.ps1
```

Otherwise:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For legacy Excel `.xls` files, install `xlrd` if needed:

```powershell
python -m pip install xlrd
```

### 4. Install and prepare Ollama

Install Ollama from its official website:

[https://ollama.com/](https://ollama.com/)

Download the model:

```powershell
ollama pull llama3.1:latest
```

Check installed models:

```powershell
ollama list
```

If PowerShell does not recognize `ollama`, try:

```powershell
& "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" list
```

Ensure Ollama is running before asking questions that require generated answers.

### 5. Run the application

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal, usually:

[http://localhost:8501](http://localhost:8501)

## How to Use

1. Start the application.
2. Upload one or more supported documents.
3. Wait for extraction, chunking, embedding, and indexing to finish.
4. Ask a question in the chat input.
5. Expand **View retrieved source excerpts** to inspect the supporting text.

Example prompts:

- What is RAG?
- Summarize the main points in the document.
- List the questions from the given file.
- How many questions are in the document?
- Compare the information in the uploaded files.

**Current limitation:** Direct question listing is implemented. The request “How many questions are in the document?” still uses the LLM instead of a dedicated deterministic counting path, so its response time and accuracy can vary.

## Configuration

The optional `.streamlit/config.toml` file controls the Streamlit theme and server settings. It is safe to commit because it contains public configuration rather than credentials.

Never commit `.streamlit/secrets.toml`, `.env` files, API keys, or other secrets.

## Retrieval Details

### Text chunking

The current app uses:

- Chunk size: 1,000 characters
- Chunk overlap: 180 characters

Source metadata is retained where available.

### Embeddings and vector search

The embedding model is:

`sentence-transformers/all-MiniLM-L6-v2`

Embeddings are configured to run on the CPU. FAISS indexes the resulting vectors.

### Hybrid retrieval

For ordinary questions, the app combines:

- FAISS similarity search
- Keyword-overlap ranking
- Additional search variants for selected topics

The retrieved passages are sent to Ollama's Llama 3.1 model.

### Question listing

The application scans indexed chunks for question marks and common question openings. It removes duplicate matches caused by overlapping chunks and includes source metadata where available.

This rule-based approach is not a complete natural-language question classifier.

## Performance Notes

The app displays three timings:

- **Search:** Time spent retrieving text or scanning chunks for direct question listing.
- **First token:** Time from starting LLM generation until the first generated content.
- **Generation:** Total time spent generating the answer.

If Search is fast but First token is slow, the bottleneck is likely model startup, local inference, available memory, or CPU/GPU resources.

The first upload or a changed set of files may take longer because the app must extract text, generate embeddings, and build the index. The FAISS index is stored in Streamlit session state rather than persisted on disk.

## Limitations

- Scanned or image-only PDFs are not processed with OCR.
- The app does not extract all text from embedded images, charts, or diagrams.
- Legacy `.xls` support may require `xlrd`.
- Retrieval quality depends on extraction, chunk boundaries, embeddings, and search logic.
- LLM answers may be incomplete or incorrect; inspect source excerpts for important information.
- The FAISS index is session-based and is rebuilt when the uploaded file set changes.
- Question listing is heuristic and may miss questions or include false positives.
- Authentication and multi-user access controls are not implemented by default.
- Public deployment requires a compatible model runtime.

## Troubleshooting

### Ollama or model errors

1. Check that Ollama is installed and running.
2. Run `ollama list`.
3. Confirm `llama3.1:latest` is listed.
4. If needed, run `ollama pull llama3.1:latest`.

### Slow answers

1. Compare Search, First token, and Generation timings.
2. If Search is fast but First token is slow, check CPU, RAM, and GPU use in Task Manager.
3. Use direct code paths for deterministic extraction and counting tasks where possible.
4. Consider reducing retrieved passages or maximum generated tokens if answer quality remains acceptable.

### No text extracted

- Check that the document contains selectable text.
- Scanned PDFs need OCR support, which is not currently included.
- Try exporting the document as a text-based PDF or `.txt` file.

## Suggested Improvements

- Add deterministic question counting.
- Add OCR for scanned PDFs.
- Add persistent FAISS index storage.
- Add document selection and per-file filtering.
- Add tests for retrieval accuracy and grounded answers.
- Make chunk size, retrieval count, and model settings configurable.
- Improve citations to identify specific chunks and PDF pages.

## Project Structure

```text
CHAT-DOCUMENT-RAG/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── config.toml
└── venv/                 # Local only; do not commit
```

## Privacy

The app sends prompts and retrieved document context to the Ollama model in its configured environment. With the default local Ollama setup, inference runs locally. The embedding model may be downloaded from Hugging Face on first use.

Only upload documents you are authorized to process, and review your runtime and dependencies before using sensitive files.

## License

No license is specified yet. Add a `LICENSE` file before distributing the project if you want to specify how others may use, modify, or redistribute it.
