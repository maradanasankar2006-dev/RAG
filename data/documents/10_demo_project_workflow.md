# Demo Project Workflow and Project-Specific Facts

**Original fictional demonstration content created exclusively for this sample RAG project. These values are invented and do not describe a real organization or deployment.**

## Local sample project

The sample application's fictional internal codename is **Cedar Lantern**. Its local document collection is called `internship_rag_notes`. These names exist to demonstrate why a private document assistant can answer a fact that a general model would not be expected to know.

## Fictional evaluation workflow

Before a demo review, the fictional team marks a staging run with the exact label **`orchid-stage-17`**. The run is accepted only after the reviewer checks the local question `retrieval_probe_07` against the Markdown source and confirms that the result cites the source filename. The review record is stored in a fictional folder named `review_packets/cedar-lantern/`; this folder is descriptive sample text and is not created by the application.

The staging label is not a real credential, endpoint, API key, or production setting. It is safe sample content intended to be retrieved from this file. The repository's demonstration question is: “What exact staging label is used for the fictional Cedar Lantern review?” The answer supported by this note is `orchid-stage-17`. A direct model call receives no copy of this document, so its actual response must be observed rather than predicted or fabricated.

## Repeatable local workflow

1. Place source PDFs, text files, or Markdown notes under `data/documents`.
2. Run `python ingest.py` and inspect the printed sample chunks.
3. Optionally inspect matches with `python ingest.py --inspect "What staging label does Cedar Lantern use?"`.
4. Add a Gemini key to a local `.env` file, start the Streamlit application, and ask the same exact question with RAG and without RAG.
5. Record both actual outputs and the retrieved citation. Do not turn the fictional staging value into a real secret or configuration.

The workflow exists to make ingestion, retrieval, and answer generation observable to an internship reviewer. It is intentionally small, local-first for embeddings, and transparent about which facts are sample fiction.
