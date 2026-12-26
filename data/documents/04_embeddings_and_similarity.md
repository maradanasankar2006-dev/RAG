# Text Embeddings and Semantic Similarity

**Original demonstration content.**

## From text to vectors

An embedding model maps a piece of text to a fixed-length vector of numbers. Texts with related meaning often receive vectors that are closer under a chosen distance measure. Embeddings are useful for finding paraphrases even when the query and document do not share the same exact words. They are not a symbolic representation of every fact in the text.

This project uses the locally run `all-MiniLM-L6-v2` Sentence Transformers model. Local inference avoids sending document text to an embedding API and avoids per-request embedding charges. The model must still be downloaded the first time it is used, so an initial run needs network access unless the model is already cached.

## Cosine similarity

Cosine similarity compares the angle between two vectors. A value closer to 1 indicates a more aligned direction; a value near 0 indicates weak directional similarity. Chroma's cosine space reports a distance, so the application converts it to a similarity-like score by subtracting the distance from 1. This is a ranking aid, not a confidence percentage.

Normalize vectors consistently and use the same embedding model for stored documents and incoming questions. Changing the embedding model changes the vector space; rebuild the index rather than mixing embeddings from different models. Store the model identity as part of operational documentation so that a result can be reproduced.

## Retrieval diagnostics

Inspect query text, top results, source labels, and score ordering when retrieval looks wrong. A poor result may come from missing source material, extraction errors, unhelpful chunk boundaries, an ambiguous question, or embedding limitations. Do not solve every retrieval problem by blindly increasing top-k: more context can add noise and consume generation context. Compare results against a small curated set of expected passages.
