"""Numeric limits that cap the cost and size of student requests."""

#: Upper bound on tokens generated per request, to cap cost per call.
MAX_TOKENS_LIMIT = 2048

#: Upper bound on how many completions a single request may ask for.
MAX_N = 1

#: Largest number of texts in one embeddings request (the OpenAI limit).
MAX_EMBEDDING_INPUTS = 2048

#: Largest total number of characters in one embeddings request (about
#: 75,000 tokens, well under the OpenAI limit of 300,000 tokens per request).
MAX_EMBEDDING_CHARS = 300_000

#: Largest number of tokens in one input when the client sends token ids
#: (the OpenAI limit for text-embedding-3 models).
MAX_EMBEDDING_TOKENS_PER_INPUT = 8191

#: Largest total number of tokens in one embeddings request, when the client
#: sends token ids (the OpenAI limit per request).
MAX_EMBEDDING_TOKENS = 300_000

#: Largest vector size a student may ask for.
MAX_EMBEDDING_DIMENSIONS = 1536

#: Largest request body of an embeddings request; it must hold MAX_EMBEDDING_CHARS
#: of accented text plus JSON escapes.
MAX_EMBEDDING_BODY_BYTES = 2 * 1024 * 1024

#: Requests larger than this are rejected before being parsed as JSON.
MAX_REQUEST_BODY_BYTES = 256 * 1024  # 256 KiB

#: Per-registration_number request budget enforced in Neon (see app/repositories/rate_limits.py).
RATE_LIMIT_MAX_REQUESTS = 20
RATE_LIMIT_WINDOW_SECONDS = 60

#: Embeddings have their own quota: a student indexing documents sends many
#: texts per request, so the chat limit would block them too early.
EMBEDDING_RATE_LIMIT_MAX_REQUESTS = 300
EMBEDDING_RATE_LIMIT_WINDOW_SECONDS = 60
