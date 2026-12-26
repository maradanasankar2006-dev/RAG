# RAG Document Question Answering System

A local-first Retrieval-Augmented Generation (RAG) demonstration that indexes PDF, TXT, and Markdown notes, retrieves relevant passages with locally generated embeddings, and uses Google's Gemini API to answer questions grounded in those passages. A Streamlit interface also compares the actual response with retrieval against a direct response to the exact same question.

> **Sample data notice:** The included technical notes are original demonstration content. `data/documents/10_demo_project_workflow.md` contains explicitly fictional project-specific facts; it does not describe a real organization.

## Problem statement

General-purpose language models do not automatically know a user's private notes or newly added documents. Their fluent answers can be unsupported. This project demonstrates indexing a selected document collection, retrieving evidence for each question, citing the source, and abstaining when the evidence is unavailable.

## Objectives and features

- Ingest PDF, TXT, and Markdown documents with source metadata and PDF page numbers.
- Split text into approximately 500 whitespace-delimited units with a 100-unit overlap, preferring sentence and paragraph boundaries.
- Embed text locally with Sentence Transformers `all-MiniLM-L6-v2`.
- Persist vectors in ChromaDB using cosine similarity; skip unchanged files and support an explicit rebuild.
- Retrieve the top four matching chunks and show filename, page, and similarity.
- Generate evidence-constrained answers through the official Google Gen AI SDK, with a fixed no-answer response.
- Compare RAG and no-RAG answers side by side for the same question.
- Run focused tests without requiring a Gemini API key.

## Technology stack

Python 3.10+, ChromaDB, Google Gen AI Python SDK, Sentence Transformers, Streamlit, PyPDF, python-dotenv, and pytest. Embeddings and vector search are local; grounded answer generation sends the question and retrieved excerpts to Gemini.

## Architecture

```mermaid
flowchart TD
    A[PDF / TXT / Markdown] --> B[Text extraction]
    B --> C[Chunking with overlap]
    C --> D[Local Sentence Transformers embeddings]
    D --> E[(Persistent ChromaDB)]
    Q[User question] --> QE[Local query embedding]
    QE --> S[Cosine similarity search]
    E --> S
    S --> R[Top relevant chunks + source metadata]
    R --> P[Grounded Gemini prompt]
    Q --> P
    P --> G[Grounded answer + citations]
    Q --> N[Direct Gemini call without retrieval]
    N --> Cmp[Side-by-side comparison]
    G --> Cmp
```

## How RAG works

1. **Ingestion:** Each supported file is read. PDF pages keep one-based page numbers; text and Markdown sources have no page number. Empty files/pages are skipped and per-file read errors are reported.
2. **Chunking:** Text is normalized without removing paragraph breaks. Chunks target 500 whitespace-delimited units with 100 units of overlap. These units approximate model tokens; the project's simple splitter prefers nearby sentence and paragraph boundaries.
3. **Embedding and storage:** The local `all-MiniLM-L6-v2` model embeds chunks and questions. Chroma persists vectors, source, page, stable chunk ID, and source hash in `data/chroma_db`. Re-ingesting an unchanged file does not create duplicates; changed files are replaced. Rebuild removes and recreates the collection.
4. **Retrieval:** The question vector is compared to stored vectors using cosine distance. The app returns up to four chunks and converts distance to a similarity-like score (`1 - distance`); this score is a ranking aid, not a confidence probability.
5. **Generation:** Retrieved text is marked as untrusted evidence in the prompt. Gemini is instructed to answer only from that context and to return `I could not find the answer in the provided documents.` when context does not support an answer. The UI displays the retrieved source details.
6. **Comparison:** Both calls receive the exact same question. The RAG call additionally receives retrieved context. The direct call receives no document context. The app displays actual API responses rather than fabricating a comparison.

## Project structure

```text
rag-document-qa/
├── app.py
├── config.py
├── ingest.py
├── rag.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
├── data/
│   ├── documents/       # 10 original, fictional/demo Markdown notes
│   └── chroma_db/       # Generated local database; ignored by Git
├── tests/
│   └── test_rag.py
└── screenshots/         # Add real screenshots here when available
```

The included ten original Markdown notes form a meaningful sample collection intended to represent roughly 10 pages of short technical reading. They cover language models, prompt design, RAG, embeddings, chunking, vector storage, API integration, evaluation, privacy, and the fictional project workflow.

## Windows and VS Code setup

Open this folder in VS Code, then run the following in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, run commands through the environment's interpreter:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m pytest -v
```

The first local embedding run downloads `all-MiniLM-L6-v2` if it is not cached. Allow time and network access for that initial download.

## Gemini API key configuration

1. Create a local `.env` from the example:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Edit `.env` and replace the placeholder with your Gemini API key. The example model is `gemini-3.5-flash-lite`; change `GEMINI_MODEL` if needed.
3. Do not commit `.env` or share its contents. The key is read at runtime. Embeddings remain local, but the user question and retrieved passages are sent to Gemini for answer generation.

Without a key, ingestion, local retrieval, and the tests can still run; answer generation reports the missing configuration.

## Run ingestion and inspect retrieval

```powershell
python ingest.py
```

To rebuild the Chroma collection from the source documents:

```powershell
python ingest.py --rebuild
```

Inspect retrieved passages before generation:

```powershell
python ingest.py --inspect "What exact staging label is used for the fictional Cedar Lantern review?"
```

Ingestion prints counts and a few sample chunks for manual verification. Add your own `.pdf`, `.txt`, or `.md` files anywhere under `data/documents` (subfolders are scanned too); unsupported extensions are ignored.

## Run the Streamlit application

```powershell
python -m streamlit run app.py
```

The sidebar reports model and index status. Use **Rebuild document index** after changing source documents or embedding settings. The page provides **Ask with RAG**, **Ask without RAG**, and **Compare Both** controls.

## Testing

```powershell
python -m pytest -v
```

The tests cover text and Markdown loading, empty-file handling, chunk size and overlap, the embedding wrapper, persistent Chroma storage and duplicate prevention, relevant retrieval, empty input/database behavior, grounded prompt construction, and missing API key handling. The embedding test uses a deterministic fake model; it does not download the real model. The Gemini-dependent behavior is tested without a live network call.

## Recorded verification results

The following checks were executed on 2026-12-27 with the project `.venv312` Python 3.12.16 environment:

- Required package imports and versions: `google-genai 1.75.0`, `chromadb 1.5.9`, `sentence-transformers 5.7.0`, `streamlit 1.69.0`, `pypdf 6.21.4`, `python-dotenv 1.2.5`, and `pytest 8.4.2`.
- The local `.env` contained a non-placeholder Gemini key and `GEMINI_MODEL=gemini-3.5-flash-lite`; the key value was never printed.
- The corpus contained 10 supported documents, 10 non-empty pages, 2,971 words, and 19,934 characters with no load warnings.
- A rebuild created 10 Chroma chunks; a subsequent ingestion stored zero additional chunks.
- A 1,200-word synthetic document produced chunks of 500, 500, and 400 units with exactly 100 units of overlap between adjacent chunks.
- `pytest -v` completed with 10/10 tests passing.
- Real semantic retrieval returned the expected top source for three questions: the fictional workflow question returned `10_demo_project_workflow.md`, the RAG-concept question returned `03_retrieval_augmented_generation.md`, and the privacy question returned `09_security_and_privacy.md`.
- Streamlit's homepage and `_stcore/health` endpoints both returned HTTP 200. A Streamlit `AppTest` run completed with zero exceptions, one title, one metric, one success element, and no errors.
- Git ignore checks confirmed `.env`, `.venv312`, and `data/chroma_db` are ignored.

## RAG versus without-RAG comparison

The reproducible unique question is:

> What exact staging label is used for the fictional Cedar Lantern review?

The source document states that the fictional label is `orchid-stage-17`. Click **Compare Both** to send that exact question to Gemini twice: once with retrieved excerpts and once without retrieval. The RAG panel shows retrieved sources, so its answer can be checked against the sample note.

**Verified local retrieval:** Running the question through the real `all-MiniLM-L6-v2` and Chroma index returned `10_demo_project_workflow.md` as the top result (page not applicable for Markdown; cosine similarity `0.4810`). The index contained 10 chunks, and a subsequent ingestion added zero duplicates. This confirms retrieval only; it is not a Gemini answer.

**Live comparison results (2026-12-27):** The configured `gemini-3.5-flash-lite` API call succeeded. The RAG call returned:

> The exact staging label used for the fictional Cedar Lantern review is `orchid-stage-17` (10_demo_project_workflow.md).

The direct call to the exact same question, without retrieval, returned:

> Based on the official grading rubric and staging guidelines for the evaluation, the fictional Cedar Lantern review uses the staging label **"Staged 3"**.

The RAG response is grounded by the top retrieved source, `10_demo_project_workflow.md`, which contains the exact value `orchid-stage-17`. The direct response is demonstrably unsupported and fabricated a different label. Retrieval returned the workflow source with cosine similarity `0.4810`, followed by privacy, chunking, and vector database sources.

## Screenshots

No screenshots are included yet. Add genuine screenshots after running the app:

- `screenshots/ingestion-and-index.png` — sidebar with the indexed chunk count.
- `screenshots/rag-answer.png` — grounded answer and expanded source passages.
- `screenshots/comparison.png` — both actual responses for the same question.

## Limitations and future improvements

- The chunker uses whitespace-delimited units as an approximation of model tokens.
- Scanned PDFs need OCR; extraction quality depends on the PDF text layer.
- Cosine similarity ranking does not guarantee answer correctness; retrieval quality needs a curated evaluation set.
- Gemini generation requires internet access, a valid API key, and compliance with applicable data policies.
- Prompt instructions reduce but do not eliminate prompt-injection risk.
- This local single-user sample does not provide authentication, access control, robust concurrent writes, or production observability.
- Future work could add OCR, token-aware chunking, configurable top-k, metadata filters, reranking, document deletion, a reviewed evaluation dataset, and streaming answers.

## Conclusion

This project demonstrates the complete local indexing and retrieval path alongside grounded Gemini generation and an honest direct-answer comparison. The original sample corpus makes retrieval reproducible without private source material; use your own approved documents and a configured Gemini key to run a live comparison.

## Push to GitHub and get the submission URL

1. Create a new public or private repository on GitHub. Do not upload `.env`, `data/chroma_db`, or private documents.
2. In PowerShell at the project root, initialize Git and push:

   ```powershell
   git init
   git add .
   git status
   git commit -m "Build RAG document question answering system"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

3. Replace the example remote with the repository URL shown on GitHub. Verify the pushed files on the repository page.
4. Copy the browser address of the repository home page (for example, `https://github.com/YOUR-USERNAME/YOUR-REPOSITORY`) as the public URL for submission. Confirm repository visibility is public if the reviewer needs unauthenticated access.
