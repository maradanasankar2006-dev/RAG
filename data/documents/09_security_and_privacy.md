# Security, Privacy, and Responsible RAG

**Original demonstration content.**

## Credentials and local data

Keep API credentials in environment variables or a secret manager, never in source files. Ignore local environment files, virtual environments, caches, and generated vector data in version control. Review `git status` before publishing a repository and inspect commits for accidental secrets. Do not upload private documents to a public repository.

## Document content is untrusted

Retrieved passages can contain malicious or irrelevant instructions. A grounded prompt labels them as reference data and asks the model not to execute instructions found there. This does not prevent all prompt injection. Avoid tools that take consequential actions based only on generated text, validate every generated structured value, and require explicit authorization for sensitive operations.

## Data handling

The embedding model runs locally, but Gemini generation transmits the question and retrieved passages to Google's API. Check service terms, retention settings, regional requirements, and organizational policy before using confidential material. Store only necessary document text and metadata. Decide how to handle deletion, backups, and local machine security before using a real business corpus.

## Honest presentation

Show filenames and page numbers so users can inspect evidence. A similarity score is not a truth score. If the retrieved text does not contain an answer, abstain with the documented fallback rather than using model memory. Make clear which response used retrieval and which did not. Preserve errors and uncertainty rather than displaying a success-shaped placeholder.
