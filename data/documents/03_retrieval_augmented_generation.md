# Retrieval-Augmented Generation

**Original demonstration content** describing the RAG workflow implemented in this project.

## Why retrieve documents?

A general model may not know a team's private handbook, a newly updated technical note, or a fictional fact created for a demonstration. Retrieval-augmented generation (RAG) searches a chosen knowledge collection for relevant passages and places those passages in the model's prompt. It combines a retrieval step with a generation step; it does not change the underlying model weights.

## The two-stage workflow

During indexing, files are extracted into text, divided into manageable overlapping chunks, converted into vectors, and stored with metadata. During a question, the same embedding model converts the question into a vector. A vector database compares that vector to stored vectors and returns the closest passages. The application builds a prompt containing those passages and the question, asks a language model to answer from that evidence, and displays the sources.

Chunking is a practical trade-off. Very large chunks can include irrelevant details and exceed a model's context budget. Very small chunks may separate a fact from its explanation. Overlap helps retain a sentence that falls near a boundary. Paragraph and sentence boundaries should be preferred, while the chunk size should be measured in tokens rather than pages.

## Retrieval is not proof

Similarity search returns approximate semantic matches, not a formal proof that a passage answers the question. A top-ranked chunk can still be irrelevant, incomplete, or out of date. A production system should measure retrieval recall, inspect source quality, handle conflicting documents, and abstain when evidence is insufficient. Similarity scores are useful diagnostics but are not probabilities that an answer is correct.

## Citations and evaluation

Source metadata such as filename and PDF page number should travel with each chunk. The answer can then cite those attributes, and a user can inspect the original text. Evaluate retrieval separately from generation: first ask whether the right passage appears in the top results, then ask whether the answer accurately reflects it. Test known-answer and no-answer questions. A RAG result is more grounded only when its cited evidence supports its claims.
