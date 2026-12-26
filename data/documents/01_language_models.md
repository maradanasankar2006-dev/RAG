# Language Models: A Practical Introduction

**Original demonstration content.** This note explains language models for the sample RAG collection; it is not a record of a real company's internal process.

## What a language model does

A language model estimates which token is likely to come next, given the tokens already in a sequence. Training adjusts a large set of numeric parameters so that the model's predictions resemble patterns found in its training material. At inference time, the model repeatedly selects or samples a next token and appends it to the current sequence. The result can look like reasoning because the model has learned many structures in language, code, and explanation. It is still a statistical generation process, not a database lookup with guaranteed factual correctness.

Text is converted into tokens before it reaches the model. A token can be a word, part of a word, punctuation, or whitespace-related unit. Therefore, a limit of 1,000 tokens does not mean exactly 1,000 words. Tokenization also explains why a long technical identifier can consume more context than a short common word.

## Training and inference are different

Pretraining exposes a model to broad examples and teaches general patterns. Fine-tuning or preference optimization may adjust behavior for a narrower task, such as following instructions or producing a desired format. Inference is the later act of providing a prompt and asking the already-trained model to generate an answer. A user prompt usually does not retrain the model or permanently add a private document to its knowledge.

## Strengths and limitations

Language models are useful for drafting, summarization, transformation, and question answering. Their fluent style can hide uncertainty: a plausible sentence may be unsupported or wrong. They can also be sensitive to prompt wording, truncated context, ambiguous terms, and conflicting evidence. A responsible application distinguishes generated text from verified records, makes uncertainty visible, and avoids presenting an unsupported guess as a sourced fact.

For a document assistant, this means the model should receive relevant evidence alongside the question. The application should preserve where that evidence came from and tell the model what to do when the evidence is absent. Evaluation should check both answer correctness and whether the cited passages genuinely support the answer.
