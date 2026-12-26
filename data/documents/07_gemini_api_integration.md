# Integrating a Generative Model API

**Original demonstration content.**

## Keep secrets outside source code

API keys grant access to a service and must not appear in code, logs, screenshots, or committed configuration. This example reads `GEMINI_API_KEY` from a local `.env` file through `python-dotenv`; `.env` is ignored by Git. The checked-in `.env.example` documents the variable names but contains only a placeholder. Rotate a key promptly if it is accidentally disclosed.

## Use the official SDK

The project uses Google's `google-genai` Python SDK. The key and model name are selected at runtime, with `gemini-3.5-flash-lite` as the sample default and `GEMINI_MODEL` available for changing it. The client receives either the grounded prompt containing retrieved context or the raw user question for the no-RAG path.

## Fail visibly and control data sharing

If the key is missing, generation should stop with a clear setup message rather than claim success or fabricate an answer. Network errors, quota limits, and empty responses should also be surfaced. Document text is sent to the configured Gemini service for grounded generation; users should not place sensitive content into a demo unless their organization's data policy permits that transfer. Embeddings remain local in this implementation, but generation is an external API call.

## Compare fairly

For a RAG-versus-direct comparison, send exactly the same question to both calls. The RAG call receives document passages, and the direct call receives no such passages. Save actual outputs only after running both against the configured model and collection. A refusal or an explicit admission of uncertainty from the direct model is a valid result; do not invent a contrast to make RAG look better.
