# Traces and metrics

The gateway records one trace span and one set of metric samples for every request to a model: chat,
completions, decisions, embeddings, reranking and parsing. Health checks, model listings and scrapes are not
recorded. Requests sent straight to a model server's own port do not pass the gateway, so only that server's
metrics see them.

## Starting the stack

`docker/observability/compose.yml` runs a trace viewer (Phoenix), Prometheus and Grafana. No model runs in
it.

```bash
docker compose -f docker/observability/compose.yml up -d
docker ps --format '{{.Names}} {{.Ports}}'     # nothing on 0.0.0.0 or [::]
```

Then tell the gateway where to send traces, in `.env`, and restart it:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006
```

| What | Address |
|:--|:--|
| Traces (Phoenix, project `aie-local-llm`) | http://127.0.0.1:6006 |
| Dashboard (Grafana, "Gateway and model servers") | http://127.0.0.1:3001 |
| Prometheus | http://127.0.0.1:9090 |

`docker compose -f docker/observability/compose.yml down` stops it; add `-v` to delete the stored traces and
metrics too. `docker/stop.sh` stops models only and leaves it running. `PHOENIX_PORT`, `GRAFANA_PORT` and
`PROMETHEUS_PORT` change the ports (with another `PHOENIX_PORT`, change the gateway's endpoint too).

None of the three asks for a password: they listen on `127.0.0.1` only, and Grafana's dashboards are
read-only. Any user or program on this machine can read them. Prometheus and Grafana use the host's network,
to reach a gateway and model servers that listen on loopback.

The stack needs no GPU. Its containers take some host memory, which the launcher's memory check counts like
any other program's.

## Traces

Without `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) nothing is exported. Traces go
over OTLP/HTTP, so another collector works too; give it credentials with `OTEL_EXPORTER_OTLP_HEADERS`.
Spans are sent in the background: if the collector is down, requests are unaffected, the gateway logs the
failures, and stopping it can take a few seconds longer.

Spans follow the [OpenInference](https://github.com/Arize-ai/openinference) conventions:

| Endpoint | Span kind |
|:--|:--|
| chat, completions | `LLM` |
| embeddings | `EMBEDDING` |
| rerank | `RERANKER` |
| systemone | `EVALUATOR` |
| parse, ocr | `TOOL` |

Each has the requested name, the entry that served, the model id, token counts where the server reports
them, the HTTP status, the error type if it failed, and for a stream the time to first token
(`gateway.ttft_ms`). A client that left is marked `gateway.client_disconnected` (with status 499 if nothing had been sent), and a request that fallbacks
were tried for has their number (`gateway.fallbacks`). Parsing adds the file's name, type, size and number of
pages. With [API keys](gateway.md#keys), `enduser.id` is the label of the caller's key, and a request refused by
a [rate limit](gateway.md#rate-limits) is marked `gateway.throttled`.

The request to the model server carries the gateway span's `traceparent`, so a server that exports traces joins
the same trace. Without an exporter the gateway passes on the caller's own.

A request can describe itself with headers:

| Header | Span |
|:--|:--|
| `traceparent` | the span joins that [W3C trace](https://www.w3.org/TR/trace-context/) |
| `X-Session-Id` | `session.id`: groups a run's traces in the viewer |
| `X-Trace-Name` | the span's name (default: the endpoint) |
| `X-Agent-Step` | `agent.step` |

Calls nest in one trace only when they carry the same `traceparent`; a session id alone groups separate
traces. To see them under the caller's own span, the client must export that span to the same viewer, with
the resource attribute `openinference.project.name=aie-local-llm` so that it lands in the same project. With
the OpenTelemetry SDK in the client:

```python
import httpx
from opentelemetry import trace
from opentelemetry.propagate import inject

with trace.get_tracer("my-app").start_as_current_span("answer a question"):
    headers = {"X-Session-Id": "run-1"}
    inject(headers)  # adds traceparent
    httpx.post(
        "http://127.0.0.1:9100/v1/embeddings",
        headers=headers,
        json={"model": "embed-default", "input": ["..."]},
    )
```

### Content

**Prompts, documents and answers are not recorded.** To record them, set `GATEWAY_TRACE_CONTENT=true` and
restart. Spans then carry `input.value` and `output.value`, cut at 64,000 characters, with inline images
replaced by their length; vectors and parsed images are never recorded. The trace viewer then stores what
your requests contain.

## Metrics

`GET /metrics` on the gateway, in Prometheus format:

| Metric | Labels | What |
|:--|:--|:--|
| `gateway_requests_total` | `endpoint`, `role`, `status` | requests |
| `gateway_request_duration_seconds` | `endpoint`, `role`, `status` | until the response ended |
| `gateway_ttft_seconds` | `model`, `role` | time to first token of a stream |
| `gateway_tokens_total` | `model`, `role`, `type` | `prompt` and `completion` tokens the servers reported |
| `host_memory_available_bytes`, `host_memory_total_bytes` | | the machine's memory |
| `gpu_process_memory_bytes` | `model`, `process_name` | GPU memory per process; `model` is empty for programs that are not this project's |

Memory is read every 5 seconds in the background. A stream that a client left has no token counts unless the
server had already sent them.

Prometheus also scrapes each model server's own `/metrics`, labelled with the entry name, so the dashboard
shows running and waiting requests, and for vLLM and SGLang the KV cache in use (llama.cpp reports none). A
server that is not running shows as down. The models and ports in `docker/observability/prometheus.yml` are those of the catalogue: change both
together, and also when an environment variable moves a port.

A server on a [Unix socket](../README.md#servers-without-a-network) has no port to scrape,
so the gateway passes its metrics on at `/metrics/<name>` (job `model-servers-via-gateway`). They are there
only while the gateway runs, and the job's address follows the gateway's. Prometheus asks about each model
whether or not it is running; the gateway's log leaves out the `503` answers for those that are not. After
changing
`prometheus.yml`, restart Prometheus:
`docker compose -f docker/observability/compose.yml restart prometheus`.

With [keys](gateway.md#access) set, `/metrics` needs one too. Give Prometheus its own, which reads nothing else
(`uv run python -m app.keys new prometheus --scope metrics`). Prometheus reads it from a file: put the value of
`AIE_KEY_PROMETHEUS` alone in `docker/observability/gateway.key` (git ignores it), mount it into the Prometheus
service at `/etc/prometheus/gateway.key`, and add to the `gateway` and `model-servers-via-gateway` jobs below. The image runs as `nobody`, so the
file has to be readable by others; keep it under a directory that other users cannot enter.

```yaml
authorization:
  credentials_file: /etc/prometheus/gateway.key
```
