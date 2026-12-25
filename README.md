# llm-gate

An OpenAI-compatible AI gateway proxy. Clients keep calling `/v1/chat/completions`; llm-gate decides which upstream provider serves each model and relays the response, streaming included.

**Author:** Dipo Oginni ([https://dipops.com](https://dipops.com))

## The problem

Once more than one team calls more than one model provider, every application ends up holding provider keys, provider URLs, and its own retry logic. Moving a workload from one model to another means changing application code. There is no single place to see which tenant sent which request, or to enforce a budget.

A gateway puts that in one place. Applications talk to one OpenAI-compatible endpoint and address models by a stable public name. The gateway owns provider credentials, routing, budgets, fallback, redaction, and telemetry.

## Status

Milestone 4: PII redaction, tracing and metrics, on top of routing, per-tenant budgets, rate limits and fallback.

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
- Per-route PII and secret redaction of requests and responses, streaming included
- OpenTelemetry GenAI spans over OTLP/HTTP, Prometheus metrics at `/metrics`, and a Grafana dashboard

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
| `redaction.py` | Patterns, JSON body redaction, and holdback buffering for streamed text. |
| `sse.py` | Rewrites streamed events so that relayed text is redacted. |
| `telemetry.py` | Prometheus metrics and OpenTelemetry GenAI spans. |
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
  openrouter:
    base_url: https://openrouter.ai/api/v1
    api_key_env: OPENROUTER_API_KEY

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

## Redaction

```yaml
providers:
  local-vllm:
    base_url: http://127.0.0.1:8000/v1

redaction:                      # default for every route
  entities: [email, phone, ssn, api_key, bearer_token, credit_card]
  request: true                 # before the body is sent upstream
  response: true                # before the reply reaches the client

routes:
  - model: internal-model
    provider: local-vllm
    redaction:                  # replaces the default for this route
      entities: []
```

Redaction is off unless a `redaction` block is present. Inside a block, `entities` defaults to all six and both directions default to on. Fallback targets use the route's setting. Matches become `[REDACTED:<entity>]`.

| Entity | What matches |
|--------|--------------|
| `email` | `name@domain.tld` |
| `phone` | North American numbers written with separators, and `+` prefixed international numbers |
| `ssn` | `123-45-6789` with hyphens |
| `api_key` | Keys with a known shape: `sk-`, Stripe, AWS access key ID, GitHub, Google, Slack, and JWTs |
| `bearer_token` | The token after `Bearer`, 16 characters or more |
| `credit_card` | 13 to 19 digits, optionally spaced or hyphenated, that pass the Luhn check |

Every string value in the request body is scanned, including tool call arguments. In responses the same applies, as does the upstream's error message.

**Streaming.** A secret can be split across chunks, so text is released only up to a point that no pattern can cross: a newline, most punctuation, a non-ASCII character, or a space that does not follow a digit, `)` or `Bearer`. Each choice and each tool call is buffered separately. The client therefore sees text slightly later than the upstream produced it. A run of more than 16 KiB with no such point is replaced by `[REDACTED:unscannable]`. If the upstream stream breaks, held text is dropped.

**Limits.** This is pattern matching, not classification. Treat it as a safety net, not a compliance control.

- Names, addresses, other national IDs, SSNs without hyphens and unprefixed secrets are not detected.
- Obfuscated values (spelled out, encoded, or split across separate messages or fields) are not detected. Digit strings that happen to look like a phone or card number are redacted.
- Object keys, numbers (as opposed to strings), data URLs, audio payloads and fields named `id`, `model`, `object`, `role`, `type` or `system_fingerprint` are not inspected.
- Request headers are not inspected. Only the request ID is forwarded upstream.
- When response redaction is on, `logprobs` are returned as `null`.

## Observability

`GET /metrics` serves Prometheus text format. Like the rest of the gateway it has no authentication, so do not expose it publicly.

| Metric | Labels |
|--------|--------|
| `tokens_total` | `tenant`, `model`, `provider`, `type` (`input`, `output`) |
| `cost_usd_total` | `tenant`, `model`, `provider` |
| `ttft_seconds` (histogram, streaming only) | `model`, `provider` |
| `fallback_total` (requests answered by a fallback) | `model`, `provider` |
| `budget_rejections_total` | `tenant`, `dimension` |

`model` is the public route name and `provider` is the configured provider name. `tenant` is a tenant listed under `tenants`, `default` when the header is absent, or `other`, so client-chosen IDs cannot create new series. Counters are per process and reset on restart. Cost is zero for a model with no price. Token counts are estimated when the upstream reports no usage.

**Traces.** Each upstream attempt is one `CLIENT` span named `chat <upstream model>` with `gen_ai.*` attributes (operation, provider, request and response model, finish reasons, input and output tokens). A failed attempt and the fallback that follows are separate spans, joined to the caller's trace if it sends `traceparent`. The gateway does not send `traceparent` upstream. Rejected requests make no upstream attempt and no span. Spans are exported only when `OTEL_EXPORTER_OTLP_ENDPOINT` or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` is set:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
```

Neither metrics, spans nor the gateway's logs record prompt or completion text. Spans do carry the tenant ID as sent.

**Dashboard.** [`dashboards/llm-gate.json`](dashboards/llm-gate.json) picks its Prometheus datasource with a `datasource` variable, the convention used by [k8s-observability-stack](https://github.com/oginnidipo/k8s-observability-stack). To load it into that stack's Grafana, create a labelled ConfigMap for the dashboard sidecar:

```bash
kubectl -n monitoring create configmap llm-gate-dashboard --from-file=dashboards/llm-gate.json
kubectl -n monitoring label configmap llm-gate-dashboard grafana_dashboard=1
```

You can also copy the file into the chart's `files/dashboards/` directory. Prometheus still needs a scrape job or `ServiceMonitor` pointing at `/metrics`; neither repository ships one. The stack's collector currently only logs the traces it receives.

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

**Streaming is relayed as bytes.** Without response redaction, chunks are forwarded as they arrive, without re-framing. With it, events are parsed and re-serialised. If the upstream fails before sending headers, the client gets a normal JSON error. If the stream breaks after headers are sent, the status can no longer change, so the gateway writes a final `data:` event carrying the error envelope and closes the stream.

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
