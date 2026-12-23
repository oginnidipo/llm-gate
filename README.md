# llm-gate

An OpenAI-compatible AI gateway proxy. Clients keep calling `/v1/chat/completions`; llm-gate decides which upstream provider serves each model and relays the response, streaming included.

**Author:** Dipo Oginni ([https://dipops.com](https://dipops.com))

## The problem

Once more than one team calls more than one model provider, every application ends up holding provider keys, provider URLs, and its own retry logic. Moving a workload from one model to another means changing application code. There is no single place to see which tenant sent which request, or to enforce a budget.

A gateway puts that in one place. Applications talk to one OpenAI-compatible endpoint and address models by a stable public name. The gateway owns provider credentials, routing, and, in later milestones, budgets, fallback, redaction, and telemetry.

## Status

Milestone 3: provider fallback and circuit breaking, on top of routing, per-tenant budgets and rate limits.

Working now:

- `POST /v1/chat/completions`, non-streaming and SSE streaming passthrough
- `GET /v1/models`, built from the configured routes
- `GET /healthz`
- YAML configuration with strict validation
- Model aliases (`upstream_model`) so the public name can differ from the provider's name
- Tenant (`X-Tenant-Id`) and request ID (`X-Request-Id`) extraction, with malformed values rejected
- Structured OpenAI-style errors for upstream failures, timeouts, and bad requests
- Per-tenant rolling token and USD budgets with built-in model pricing and config overrides
- Sliding-window request and token rate limits with `Retry-After` and `X-RateLimit-*` headers
- Ordered provider/model fallback with a closed/open/half-open circuit breaker per target

Planned, in order:

1. PII redaction at the request and response boundary
2. OpenTelemetry GenAI traces, Prometheus metrics, and a Grafana dashboard

Not in scope yet: client authentication, embeddings, and the Responses API.

## Architecture

```
client ──HTTP──> llm-gate ──HTTP──> provider A (OpenAI-compatible)
                    │
                    ├──────────────> provider B
                    │
                    └──────────────> provider C (local vLLM, Ollama, ...)
```

| Module | Responsibility |
|--------|----------------|
| `config.py` | Pydantic schema and YAML loading. Rejects unknown keys, duplicate keys, unknown providers, duplicate routes, and missing provider credentials. |
| `models.py` | OpenAI-compatible request, response, usage, and error shapes. |
| `router.py` | Resolves a public model to a provider, extracts tenant and request context from headers, and dispatches upstream with `httpx.AsyncClient`. |
| `pricing.py` | Built-in model pricing table, USD cost calculation, and fallback token estimation. |
| `limits.py` | Thread-safe sliding-window rate limits and rolling token/USD budget enforcement. |
| `breaker.py` | Closed/open/half-open circuit breaker. |
| `app.py` | FastAPI routes, policy enforcement, streaming relay, and translation of upstream failures into client-facing errors. |
| `cli.py` | `llm-gate serve` and `llm-gate validate`. |

## Quickstart

Requires Python 3.11 or newer.

```bash
git clone https://github.com/oginnidipo/llm-gate.git
cd llm-gate
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

export OPENAI_API_KEY=...
export OPENROUTER_API_KEY=...

llm-gate validate --config examples/config.yaml
llm-gate serve --config examples/config.yaml
```

Send a request:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'x-tenant-id: team-a' \
  -d '{"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}'
```

Stream one:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model": "llama-3.1-8b", "stream": true, "messages": [{"role": "user", "content": "hello"}]}'
```

Any OpenAI SDK works by pointing `base_url` at the gateway.

## Configuration

See [`examples/config.yaml`](examples/config.yaml).

```yaml
providers:
  openai:
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY   # name of the env var, never the key itself
    timeout_seconds: 60

routes:
  - model: llama-3.1-8b           # name clients use
    provider: openai
    upstream_model: gpt-4o-mini   # optional name sent upstream
```

Provider keys are referenced by environment variable name. If a referenced variable is unset, the gateway refuses to start. A config that fails validation exits with status 2 and lists every problem it found.

## Fallback and circuit breaking

```yaml
providers:
  openai:
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    circuit_breaker: {failure_threshold: 5, cooldown_seconds: 30}

routes:
  - model: gpt-4o
    provider: openai
    fallbacks:                     # tried in this order
      - provider: openrouter
        upstream_model: openai/gpt-4o
```

- A target fails on a connection error, timeout, protocol error, non-JSON reply, 5xx, 401, 403, 408 or 429. The next target is tried. Other 4xx responses are the caller's error and are returned as they are.
- Each provider and upstream model pair has its own breaker. `failure_threshold` consecutive failures open it. After `cooldown_seconds` one probe request is let through: success closes the circuit, failure reopens it.
- If every target that was tried fails, the client gets the last error. If none could be tried, it gets 503 with `Retry-After`.
- A streaming request can fail over only before the upstream starts responding. A stream that breaks midway counts against the breaker and ends with an error event.
- A fallback is priced by its upstream model name, so add a `pricing` entry for any model without a built-in price.
- Breaker state is in memory and per process.

## Design decisions

**Pass requests through, validate only what routing needs.** The gateway checks `model`, `messages`, and `stream`, then forwards the rest of the body unchanged. New provider parameters work without a gateway release.

**Errors use the OpenAI error envelope.** Clients that already parse `{"error": {...}}` need no changes.

| Condition | Status | `error.code` |
|-----------|--------|----------------|
| Unknown model | 404 | `model_not_found` |
| Invalid JSON or request | 400 | `invalid_json`, `invalid_request` |
| Malformed `X-Tenant-Id` or `X-Request-Id` | 400 | `invalid_header` |
| Tenant rate limit exceeded | 429 | `rate_limit_exceeded` |
| Tenant token or USD budget exceeded | 429 | `budget_exceeded` |
| Upstream 4xx (except 401/403) | same as upstream | `upstream_rejected_request` |
| Upstream 401/403 | 502 | `upstream_error` |
| Upstream 5xx | 502 | `upstream_error` |
| Upstream unreachable | 502 | `upstream_unavailable` |
| Upstream timeout | 504 | `upstream_timeout` |
| Every target's circuit is open | 503 | `circuit_open` |

An upstream 401 or 403 means the gateway's own provider key was rejected. That is not something the caller can fix, so it is reported as a gateway failure. Upstream 429 responses keep their status and `Retry-After` header.

**Streaming is relayed as bytes.** Chunks are forwarded as they arrive, without re-framing. If the upstream fails before sending headers, the client gets a normal JSON error. If the stream breaks after headers are sent, the status can no longer change, so the gateway writes a final `data:` event carrying the error envelope and closes the stream.

**Client credentials are not forwarded.** The gateway replaces the `Authorization` header with the provider key for the selected route. `X-Tenant-Id` stays at the gateway and is not sent upstream.

**Logs are structured and exclude content.** Each completed request logs one JSON line with request ID, tenant, model, provider, status, duration, and token usage. Prompts and completions are not logged.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest -v
```

The integration tests start the gateway and a mock OpenAI-compatible upstream on real local ports and exercise both over HTTP.

## License

MIT. See [LICENSE](LICENSE).
