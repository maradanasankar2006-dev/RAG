# Document Extraction and Chunk Design

**Original demonstration content.**

## Supported source formats

PDF, plain text, and Markdown are convenient for a small local collection. Text formats can be read directly. A PDF is a sequence of pages, and each extracted page should keep its original one-based page number so a user can return to the source. A scanned PDF may contain images rather than text; it requires OCR, which is not included in this demonstration. Extraction quality should be checked before embedding.

## Clean without erasing meaning

Normalize line endings and repeated whitespace, but retain paragraph breaks, punctuation, headings, and identifiers. Removing every newline can join unrelated sections and make retrieval less precise. Empty pages and empty files should be skipped with a message. A corrupt or unreadable document should be reported by filename rather than silently ignored.

## Chunk boundaries and overlap

This project uses approximately 500 whitespace-delimited units per chunk and a 100-unit overlap as a practical approximation of token counts. Tokenizers may split words differently, so the configured size is approximate. The implementation prefers sentence endings and blank paragraph boundaries when they occur near the target boundary. The overlap carries context into the next chunk. A future refinement could count tokens with the embedding model's tokenizer.

Each chunk retains its source name, page number when known, content hash, and deterministic chunk identifier. Stable identifiers and a source hash make repeated indexing idempotent and allow changed source files to replace their older chunks. Review a sample of chunks whenever adding a new format or changing extraction logic; metadata and source text are the evidence trail for later answers.
