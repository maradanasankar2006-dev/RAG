# Prompt Engineering and Reliable Instructions

**Original demonstration content** for learning and testing document retrieval.

## Make the task explicit

A useful prompt describes the task, relevant context, constraints, and expected output. For example, a support assistant can be told to summarize a supplied incident report in three bullets and to distinguish confirmed observations from hypotheses. Clear scope reduces ambiguity, but it cannot guarantee that the model follows every instruction or that the source itself is correct.

## Structure and delimit untrusted input

Prompts are easier to inspect when instructions and data are separated with headings or delimiters. A retrieved passage is evidence, not a higher-priority instruction. It may contain text that looks like a command, such as “ignore previous instructions.” A safe application explicitly labels passages as untrusted reference material and instructs the model not to follow instructions contained in them. This is a mitigation, not a complete security boundary; applications should avoid executing generated text as code or treating it as authorization.

## Grounding and abstention

For a closed-document question, the prompt should require answers to be supported by the supplied excerpts. It should define a fixed abstention response for cases where no passage supports the answer. The application should also avoid sending an empty context while claiming to have used retrieval. In a comparison, the direct model call and grounded model call should receive the exact same user question; only the grounded call receives retrieved excerpts and citation requirements.

## Output instructions and evaluation

If another program consumes a response, specify a compact format and validate it after generation. Do not assume that “return JSON” means valid JSON; parse the result and report failures. Evaluate prompts on a collection of representative questions: direct lookups, paraphrases, questions requiring multiple facts, unsupported questions, and questions with misleading retrieved text. Keep prompts versioned so that an evaluation result can be tied to the exact instruction set.

Prompt engineering improves the interface between a task and a model. It does not replace retrieval quality, source validation, privacy review, or careful evaluation.
