# Local Vector Databases and ChromaDB

**Original demonstration content.**

## What a vector database stores

A vector database stores vector representations alongside identifiers, original text, and metadata. It supports nearest-neighbor queries that locate vectors close to a query vector. In a RAG application, the original chunk is returned with its vector so that the model can read meaningful text rather than a list of numbers.

## Chroma in this project

ChromaDB runs locally with persistent storage under `data/chroma_db`. The project creates a collection named `internship_rag_notes` and configures cosine distance. Each record contains a deterministic chunk ID, the chunk text, the local embedding, source filename, page number, and source hash. The database directory is ignored by Git because it is generated state and can be rebuilt from the source documents.

## Idempotency and rebuilds

Repeated ingestion should not multiply identical records. Before adding a source, the index checks the stored source hash. If the file content is unchanged, its existing records are kept. If the content changes, its old records are removed and replaced. A rebuild deliberately drops and recreates the project collection before indexing the available documents.

Treat the database as derived data, not as the only copy of important documents. Back up source files, and rebuild after changing the embedding model or collection schema. Keep rebuild operations explicit because they remove indexed vectors. For a larger multi-user service, access control, backups, migrations, concurrency, and retention would need more rigorous design.
