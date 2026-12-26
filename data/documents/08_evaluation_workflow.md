# Evaluating a Document Question Answering System

**Original demonstration content.**

## Separate retrieval from answer generation

A final answer can be wrong because the relevant passage was never retrieved or because the model misread a passage that was retrieved. Record expected source passages for test questions. Retrieval evaluation can measure whether those passages appear within top-k results. Answer evaluation checks factual correctness, completeness, abstention behavior, and citation support.

## Build a useful test set

Include direct factual lookups, paraphrased questions, questions that combine facts, questions whose answers are absent, and questions that would be tempting to guess. Include documents with similar terminology and a question that tests page citations. Keep a stable expected-answer set and note the source version and embedding model used for each run.

## Observe, do not fabricate

A useful experiment records the question, retrieved chunks, similarity ranking, prompt or prompt version, model name, generated answer, and whether the answer is supported by the cited text. For comparison, run the direct model and RAG model with the same question. Do not fill in an unavailable direct response from memory or present a mocked test as a live API result.

## Iterative improvement

If relevant material is absent from top-k, inspect document extraction, chunking, query wording, embedding model, and collection freshness. If retrieval is good but the answer is weak, inspect context assembly, prompt clarity, model selection, and output length. Change one factor at a time when practical. A small manually reviewed dataset is more useful than a single impressive demo answer.
