# ai-semantic-cache

An OpenAI-compatible proxy that returns a cached completion when a new prompt is
semantically close to one it has already answered. Responses live in a local
SQLite database; no Redis, vector database, or hosted service is required.

Built in Python for local AI, LLM, and RAG engineering workflows—designed to run offline with deterministic tests and zero paid API dependencies.

## Problem

LLM-backed products spend latency and money answering prompts they have already
answered. Exact-match caches only help when the request is byte-identical, which
rarely happens once users rephrase a question, add punctuation, or switch case.
A semantic cache embeds the prompt, compares it with prompts already seen for the
same model and project, and serves the previous response when cosine similarity
crosses a configurable threshold. Misses are forwarded upstream and stored, so
the cache warms itself from normal traffic.

## Quickstart

**1. Install**

```bash
cd ai-semantic-cache
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

**2. Configure**

```bash
cp .env.example .env
```

Point `SEMANTIC_CACHE_UPSTREAM_BASE_URL` at any OpenAI-compatible server
(Ollama, vLLM, LM Studio, OpenAI itself). The default configuration uses the
offline hash embedder, so no embedding API key is needed to start.

```dotenv
SEMANTIC_CACHE_UPSTREAM_BASE_URL=http://localhost:11434/v1
SEMANTIC_CACHE_SIMILARITY_THRESHOLD=0.90
```

**3. Run and ask twice**

```bash
semantic-cache
```

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.1","messages":[{"role":"user","content":"What is WAL mode in SQLite?"}]}' \
  -D - -o /dev/null
```

Repeat the request with a light paraphrase, such as
`"what is wal mode in sqlite"`. The first response carries
`x-semantic-cache: miss`; the second carries `x-semantic-cache: hit`,
`x-semantic-cache-similarity`, and the age of the cached answer.

## Architecture

```text
                       ┌──────────────────────────────┐
  POST /v1/chat/       │ FastAPI proxy                │
  completions ────────▶│  auth → extract prompt       │
                       │  embed → cosine lookup       │
                       └───────┬──────────────┬───────┘
                               │ hit          │ miss
                               ▼              ▼
                    ┌────────────────┐  ┌────────────────────┐
                    │ SQLite cache   │  │ Upstream LLM API   │
                    │ WAL, per-thread│  │ /v1/chat/completions│
                    │ connections    │  └─────────┬──────────┘
                    └────────────────┘            │
                               ▲                  │ response
                               └──── store ◀──────┘
```

- `src/ai_semantic_cache/store.py` owns the SQLite schema, versioned
  migrations, TTL checks, LRU eviction, statistics, and the numpy cosine scan.
  Each thread gets its own connection; WAL mode keeps readers from blocking the
  writer.
- `src/ai_semantic_cache/embeddings/` contains two interchangeable providers.
  `HashingEmbedder` is a deterministic signed feature-hash embedder over word
  unigrams, word bigrams, and character n-grams; it is L2-normalised and needs
  no network. `OpenAIEmbedder` calls any `/v1/embeddings` endpoint.
- `src/ai_semantic_cache/proxy.py` implements the OpenAI-compatible surface:
  request validation, cache lookup/store, SSE relay, auth, and admin routes.
- `src/ai_semantic_cache/config.py` loads `SEMANTIC_CACHE_*` environment
  variables through pydantic-settings.

Cached embeddings and responses are scoped by `(namespace, model)`. Exact
fingerprints are unique, so a repeat of the same prompt refreshes the existing
row instead of duplicating it. Every namespace has a maximum entry count;
the least-recently-used entries are evicted inside the same transaction as the
write that overflows it.

## Usage

### Cache headers

| Header | Meaning |
| --- | --- |
| `x-semantic-cache` | `hit` or `miss` |
| `x-semantic-cache-similarity` | Cosine similarity of the matched prompt (`hit` only) |
| `x-semantic-cache-age` | Seconds since the cached response was stored (`hit` only) |
| `x-semantic-cache-entry` | SQLite row id of the matched entry (`hit` only) |
| `x-semantic-cache-hit-count` | Number of times the entry has been served (`hit` only) |
| `x-semantic-cache-namespace` | Namespace that served the response (`hit` only) |

### Measuring cache hits

The proxy reports its own hit/miss decision, so measurement needs no log
parsing:

```python
import time

import httpx

PROMPTS = [
    "How do I enable WAL mode in SQLite?",
    "how do i enable wal mode in sqlite",
]

for prompt in PROMPTS:
    started = time.perf_counter()
    response = httpx.post(
        "http://localhost:8080/v1/chat/completions",
        json={"model": "llama3.1", "messages": [{"role": "user", "content": prompt}]},
        timeout=120,
    )
    elapsed = time.perf_counter() - started
    print(
        f"{response.headers.get('x-semantic-cache', 'error'):4s} "
        f"{elapsed * 1000:8.1f} ms  "
        f"similarity={response.headers.get('x-semantic-cache-similarity', '-')}"
    )
```

The second line should print `hit` with a similarity close to `1.0` and a much
smaller latency than the upstream-backed first line.

### Namespaces and projects

Send `x-semantic-cache-namespace` to partition the cache. The default namespace
is configured with `SEMANTIC_CACHE_DEFAULT_NAMESPACE`; model names are always
part of the lookup, so responses from different models never mix.

```bash
curl -s http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'x-semantic-cache-namespace: support-bot' \
  -d '{"model":"llama3.1","messages":[{"role":"user","content":"Reset my password"}]}'
```

### Streaming

Requests with `"stream": true` are relayed chunk-by-chunk as Server-Sent Events.
The proxy aggregates assistant deltas and usage while forwarding them; after the
stream finishes it stores a non-streaming completion envelope under the prompt
embedding. The next equivalent non-streaming request can therefore be served
from cache. Streaming requests themselves always go upstream because a cached
completion cannot be replayed without buffering it first.

```bash
curl -N http://localhost:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.1","stream":true,"messages":[{"role":"user","content":"Count to three"}]}'
```

### Admin endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/admin/stats` | Entries, hits, expired rows, models, and limits per namespace |
| `POST` | `/admin/purge` | Delete entries; body accepts `namespace`, `model`, `expired_only` |
| `GET` | `/health` or `/health/live` | Liveness |
| `GET` | `/health/ready` | Database and provider readiness |

```bash
curl -s http://localhost:8080/admin/stats
curl -s -X POST http://localhost:8080/admin/purge \
  -H 'Content-Type: application/json' \
  -d '{"namespace":"support-bot","expired_only":true}'
```

If `SEMANTIC_CACHE_PROXY_API_KEY` is set, every `/v1` and `/admin` request must
send `Authorization: Bearer <key>`. Health probes stay unauthenticated. The key
for the upstream API is configured separately with
`SEMANTIC_CACHE_UPSTREAM_API_KEY`.

### Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `SEMANTIC_CACHE_CACHE_DB_PATH` | `./data/semantic_cache.db` | SQLite database file |
| `SEMANTIC_CACHE_DEFAULT_NAMESPACE` | `default` | Namespace used when the header is absent |
| `SEMANTIC_CACHE_SIMILARITY_THRESHOLD` | `0.93` | Minimum cosine similarity for a hit |
| `SEMANTIC_CACHE_TTL_SECONDS` | `86400` | Entry lifetime; `0` disables expiry |
| `SEMANTIC_CACHE_MAX_ENTRIES_PER_NAMESPACE` | `10000` | LRU cap per namespace |
| `SEMANTIC_CACHE_EMBEDDING_PROVIDER` | `hash` | `hash` or `openai` |
| `SEMANTIC_CACHE_EMBEDDING_DIMENSIONS` | `256` | Hash dimensions or requested API dimensions |
| `SEMANTIC_CACHE_EMBEDDING_MODEL` | `text-embedding-3-small` | Model for the OpenAI provider |
| `SEMANTIC_CACHE_EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Embeddings base URL |
| `SEMANTIC_CACHE_EMBEDDING_API_KEY` | empty | Embeddings bearer token |
| `SEMANTIC_CACHE_EMBEDDING_TIMEOUT_SECONDS` | `30` | Embeddings request timeout |
| `SEMANTIC_CACHE_UPSTREAM_BASE_URL` | `http://localhost:11434/v1` | Upstream OpenAI-compatible API |
| `SEMANTIC_CACHE_UPSTREAM_API_KEY` | empty | Upstream bearer token |
| `SEMANTIC_CACHE_UPSTREAM_TIMEOUT_SECONDS` | `120` | Upstream request timeout |
| `SEMANTIC_CACHE_PROXY_API_KEY` | empty | Optional client-facing bearer token |
| `SEMANTIC_CACHE_HOST` | `0.0.0.0` | Bind host for `semantic-cache` |
| `SEMANTIC_CACHE_PORT` | `8080` | Bind port for `semantic-cache` |
| `SEMANTIC_CACHE_LOG_LEVEL` | `info` | Uvicorn log level |

Set `SEMANTIC_CACHE_EMBEDDING_PROVIDER=openai` and provide
`SEMANTIC_CACHE_EMBEDDING_API_KEY` to replace the offline hashing embedder with
a hosted embedding model. The hashing embedder is lexical by design; it is fast
and hermetic, but a real embedding model is better at matching true paraphrases.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest -q
```

The suite uses `httpx.MockTransport` and the hash embedder, so it runs fully
offline. GitHub Actions runs the same commands on Python 3.11 and 3.12.

### Docker

```bash
docker build -t ai-semantic-cache .
docker run --rm -p 8080:8080 \
  -e SEMANTIC_CACHE_UPSTREAM_BASE_URL=http://host.docker.internal:11434/v1 \
  -v semantic-cache-data:/data \
  ai-semantic-cache
```

The image runs as a non-root user, stores the database in `/data`, and exposes
a container healthcheck against `/health/live`.

## Limitations

- Similarity search is an in-process numpy scan over the rows for one namespace
  and model. It is fast for tens of thousands of entries; larger corpora should
  be sharded across namespaces or moved to a dedicated vector index.
- The offline hash embedder captures lexical overlap, not meaning. Use the
  OpenAI-compatible provider when synonym and paraphrase recall matters.
- The prompt fingerprint covers the model and the role-labelled user/assistant
  text. Sampling parameters are not part of the key; encode any parameter that
  must change the answer into the prompt.
- Expired rows are excluded from lookups and can be removed with the purge
  endpoint; there is no background expiry worker.
- This is a single-node cache. SQLite WAL handles concurrent readers and one
  writer per process, but it is not a distributed cache.

## License

Apache-2.0. See [LICENSE](LICENSE).
