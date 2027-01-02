# The gateway: one address for every model

The gateway (`app/`) serves chat, typed decisions, embeddings, reranking and document parsing from one
OpenAI-compatible address, meant to be the only address a client needs. It runs no model itself: models
[register](#which-models-it-serves) as the launcher starts them. It can also
[start a model for a request](#starting-on-request), if the model allows it, and
[stop one](#stopping-a-model) when told to.

```bash
uv sync
uv run python -m app        # the address in config/models.yaml: http://127.0.0.1:9100
```

`uv run uvicorn app.main:app --port <port>` works too. The gateway is the way to the models, which are on
[Unix sockets](../README.md#servers-without-a-network); `/health` shows one as
`http://<name>.socket/v1`, an address only the gateway can use. A model started with `--tcp` also answers on its
own port on `127.0.0.1` (the benchmarks need that).

## Which models it serves

Starting a model registers it: the gateway reads the labels the launcher puts on each container.

- `up` (or a `run.sh` script) registers the model at the socket or port it was started with. A model that is not in the
  catalogue is served under its container's name and its model id.
- `down` removes it, as does `docker stop` or a server that exits. Either change takes a few seconds to show.
- A local model is served only while registered. Something else answering on its port is not taken for it.
- A server run elsewhere (`base_url`) needs no registration.

The gateway needs `docker` for this.

## Naming a model

A request's `model` is looked up as an **alias**, then an **entry name**, then a **model id**, all from
`config/models.yaml`. The server receives the model id it serves.

| Alias | Entry | Use |
|:--|:--|:--|
| `chat-main` | `qwen3.5-9b` | chat |
| `judge` | `gemma-4-26b` | chat at temperature 0, at most 512 tokens unless the request says otherwise |
| `decision-fast`, `kev-latest`, `jev-latest` | `kev-4b` | typed decisions |
| `embed-default`, `embed-fast` | `embed-8b`, `embed-8b-nvfp4` | embeddings |
| `rerank-default` | `rerank-8b` | reranking |
| `parser-doc` | `parse` | document parsing |

An alias keeps client code unchanged when the model behind it changes. A changed `embed-*` alias means other
vectors: rebuild any index made with the old model.

An alias or an entry may carry `default_params`. They fill only the fields a request does not send; an alias's
win over the entry's.

## Endpoints

Each is also served without `/v1`; `/metrics` and `/health` have no `/v1` form.

| Endpoint | Models | What the gateway does |
|:--|:--|:--|
| `POST /v1/chat/completions` | chat, parse | passes the request on; for the parser, within its [limits](#limits) |
| `POST /v1/completions` | chat | passes the request on |
| `POST /v1/systemone` | decision | passes the request on |
| `POST /v1/embeddings` | embed | passes it on, or applies the model's input format |
| `POST /v1/rerank` | rerank | scores each document with `/classify` |
| `POST /v1/parse`, `POST /v1/ocr` | parse | builds the parser's request from an image |
| `GET /v1/models`, `GET /v1/models/{id}` | all | names, with `role` and `status` |
| `GET /v1/model/info` | all | entry, model, runtime, status and planned memory |
| `POST /v1/model/stop` | all | [stops](#stopping-a-model) the model's container (`admin` scope) |
| `GET /health`, `/health/{role}` | all | the running models; a role with none is a 503 |
| `GET /health/liveliness`, `/health/readiness` | - | the process answers; its configuration is loaded |
| `GET /metrics` | - | Prometheus metrics (not under `/v1`) |
| `GET /metrics/{entry}` | all | a running model server's own `/metrics`, passed on (not under `/v1`) |

Where the gateway passes a request on, every field reaches the server, including tools, `response_format`,
`reasoning_effort`, `chat_template_kwargs` and image input, and the server's answer comes back unchanged.
Streaming works as with the server itself.

A model counts as running when its server answers `/health`, or `/v1/models` for SGLang, whose `/health`
runs a generation and takes about a second. The answer is kept for 3 seconds.

## Chat

```bash
curl http://127.0.0.1:9100/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "chat-main", "messages": [{"role": "user", "content": "hi"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9100/v1", api_key="not-needed")
client.chat.completions.create(model="chat-main", messages=[{"role": "user", "content": "hi"}])
```

## Embeddings

Add `input_type` (`query`, or `passage` / `document`) and the gateway applies the embedder's format: its
prefix, the escaping of control markers and `add_special_tokens: false`.

```bash
curl http://127.0.0.1:9100/v1/embeddings -H "Content-Type: application/json" \
  -d '{"model": "embed-default", "input": ["How long is the warranty?"], "input_type": "query"}'
```

Without `input_type` the input is sent as it is, so a client that formats its own text (see
[Auxiliary services](aux-services.md)) is not prefixed twice. The OpenAI SDK passes it with
`extra_body={"input_type": "query"}`.

## Reranking

```bash
curl http://127.0.0.1:9100/v1/rerank -H "Content-Type: application/json" \
  -d '{"model": "rerank-default", "query": "How long is the warranty?",
       "documents": ["The warranty lasts two years.", "Returns take five days."],
       "top_n": 2, "return_documents": true}'
```

The answer has `results`, best first, each with `index`, `relevance_score` and, if asked for, `document`;
`meta.tokens.input_tokens` counts what was read. `relevance_score` is the logistic function of the model's
raw score, so it lies between 0 and 1. Text documents only; at most 32 are scored at a time per request.

## Document parsing

One image per request, as a file upload or as JSON:

```bash
curl http://127.0.0.1:9100/v1/parse -F model=parser-doc -F file=@page.png

curl http://127.0.0.1:9100/v1/parse -H "Content-Type: application/json" \
  -d '{"model": "parser-doc", "output_format": "text", "image_base64": "'"$(base64 -w0 page.png)"'"}'
```

The JSON form takes one of `image_base64`, `url`, or `document` (`{"type": "image_url", "image_url": "..."}`,
or the same with `document_url`). The answer is `{"object": "ocr", "model", "pages": [{"index", "markdown",
"finish_reason"}], "usage_info": {"pages_processed"}}`.

- PNG, JPEG, WEBP, GIF, BMP and TIFF, up to `gateway.max_upload_mb` (20). PDF files are not accepted: send
  each page as an image.
- URLs must be base64 `data:` URLs. The gateway does not fetch from the network.
- `output_format` is `markdown` (default) or `text`. The box and class tokens are removed; tables stay as the
  model writes them (LaTeX), which differs from the model repository's own postprocessing.
- `finish_reason: "length"` means the page was cut off.

### Limits

```yaml
gateway:
  parse:
    max_concurrent: 2          # pages at the parser at once
    max_waiting: 8             # requests that may wait, each holding its upload
    queue_timeout_seconds: 30  # longest wait for a turn
    min_available_gib: 4       # no page is sent with less host memory available
    max_megapixels: 40
```

An image is checked before a model is started for it. Its type is read from its first bytes, not from its name
or declared content type, and its width and height from its header.

| Refusal | When |
|:--|:--|
| 413 | the file is over `max_upload_mb`, or the image over `max_megapixels` (a small file can decode to a huge image) |
| 415 | not one of the types above |
| 400 | a supported type that cannot be read |
| 503 `parser_busy` | every place is taken, or no turn came within `queue_timeout_seconds` |
| 503 `low_memory` | less than `min_available_gib` of host memory is available |

Both 503s carry `Retry-After`. The memory is read after any [auto-start](#starting-on-request), so that idle
models may first be stopped to make room. On a DGX Spark, two 40-megapixel pages at once lowered the available
memory by about 2 GiB, so the default floor of 4 leaves as much again. A page of up to 40 megapixels covers A4 and US letter scanned at
600 dpi; raise `max_megapixels` (150 at most) for larger sheets.

Each request keeps its upload in memory, so the gateway holds at most `max_concurrent` + `max_waiting` of them
(10), whether they are being parsed, waiting for a turn or waiting for the parser to start. One more is refused
at once with `parser_busy`, before its upload is read. A client that uploads slowly keeps its place meanwhile.

### Chat requests to the parser

`/v1/chat/completions` also takes the parser, within the same limits. So that nothing gets past them, such a
request:

- holds text parts and at most one `image_url` part, whose URL is a base64 `data:` URL;
- asks for one answer (`n`);
- sets neither `mm_processor_kwargs` nor `media_io_kwargs`.

Anything else is a 400. A chat request has to be read before the gateway knows it is for the parser, so its size
is checked, and its place taken, only after that. A streamed answer holds its turn until it ends.

## Typed decisions

A decision model answers typed questions about a text and returns probabilities instead of prose.

```bash
uv run python -m app.aux_models up kev-4b     # jaredpalmer/kev-4b on SGLang, about 19 GiB
```

```bash
curl http://127.0.0.1:9100/v1/systemone -H "Content-Type: application/json" -d '{
  "model": "kev-latest",
  "state": "Shoes arrived two weeks late and in the wrong size. Also I see two charges on my card.",
  "questions": {
    "department": {"type": "choice", "instructions": "Which team should handle this?",
      "criteria": {"returns": "Exchanges, refunds, wrong items", "billing": "Charges and payments"}},
    "escalate": {"type": "noul", "instructions": "Does this need urgent human attention?"},
    "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
      "criteria": ["Calm", "Frustrated", "Very angry"]}
  }
}'
```

- `noul` is yes or no and returns the probability of yes. `choice` returns the chosen option, a `confidence`
  and a probability for each. `score` returns an expected value and a probability for each level; the most
  likely level can be a better reading than the expected value.
- Each question's prompt, text included, can be up to 16,377 tokens. Every question reads the whole text
  again, so it is fast for short texts only: on this machine, three questions took about 0.1 s on 200 words,
  0.8 s on 2,000 and 7 s on 15,000 (measured against the server itself).
- `fetch kev-4b` downloads the adapter and the model it was trained on. Below about 10.82 GiB of GPU memory
  the server still starts but accepts shorter questions only.

## Starting on request

A request for a model that is not running gets a 503 that says what the model needs, how much memory is free and
the command that starts it. The gateway starts it instead when the entry has `auto_start: true` in
`config/models.yaml` **and** either the request asks (`X-Auto-Start: true`, or `?auto_start=true`) or
`gateway.auto_start` is on. The catalogue ships with `auto_start` on every model and the switch off, so a model
starts only for a request that asks.

```bash
curl http://127.0.0.1:9100/v1/embeddings -H "Content-Type: application/json" -H "X-Auto-Start: true" \
  -d '{"model": "embed-default", "input": ["How long is the warranty?"]}'
```

- **One start per model.** Requests that arrive while it loads wait for it. After
  `gateway.startup_timeout_seconds` (600) they get a 503 with `Retry-After`; the load goes on.
- **The launcher does the start**, with its memory check and queue. The catalogue's settings apply; the
  variables that change a start by hand (`NEMOTRON_EMBED_PORT` and the like) do not.
- **Nothing is downloaded.** The image and every file must already be on the machine
  (`uv run python -m app.aux_models fetch NAME`), and the server runs without access to Hugging Face.
- After a start fails, requests get the same answer for a minute. The gateway's log says why it failed.

**Making room.** If the model does not fit, the gateway stops the models that have been unused longest, but only
ones that all of these hold for:

- the gateway started it (never a container started by hand, or another program's), and it has `auto_start`;
- it has not been used for `gateway.idle_eviction_seconds` (900), counted from the gateway's own start for
  models it finds running;
- no request for it is in flight through the gateway.

Nothing is stopped unless that makes enough room. Only requests through the gateway count as use. A model
started by hand stays up until something says to stop it.

## Stopping a model

```bash
curl http://127.0.0.1:9100/v1/model/stop -H "Content-Type: application/json" -d '{"model": "chat-main"}'
```

The answer is `{"model": "chat-main", "stopped": ["qwen3.5-9b"]}`, with an empty list if it was not running.

- `model` is an alias, an entry name or a model id. A model id that several running entries serve stops
  each of them.
- **However it was started**, by hand or by the gateway, and whether or not it has `auto_start`.
- **Requests it is answering fail**, as with `uv run python -m app.aux_models down NAME`.
- A model the gateway is still starting answers 409: stop it once it is ready, or with `down`.
- A server run elsewhere (`base_url`) is not stopped from here.
- With keys set, it takes one with the `admin` scope.
- The body has to be sent as `Content-Type: application/json`.

The next request that asks starts the model again, and so does any request for it if `gateway.auto_start`
is on.

## Fallbacks

A chat or embedding entry can name others to answer in its place, tried in order:

```yaml
models:
  my-model:
    fallbacks: [other-model]
```

They are used when the model is not running and cannot be started, or when it fails with a connection error or a
5xx before the first byte of its answer. Not after a 4xx or a timeout, and not once a stream has begun. Only
fallbacks that are already running are used. Embedding entries must both declare the same `vector_space`:
vectors from different models must not be mixed. No fallback is configured by default.

## Errors and headers

Errors have the OpenAI shape, `{"error": {"message", "type", "param", "code"}}`:

| Status | Meaning |
|:--|:--|
| 400 | a bad request, a model that does not serve this endpoint, or an unlisted `Host` |
| 401 | a missing or wrong key |
| 403 | the key lacks the scope, or an unlisted `Origin`: see [Access](#access) |
| 404 | no such model |
| 409 | `model_busy`: the model is being started or stopped |
| 413 | the upload or the image is too large: see [Document parsing](#limits) |
| 415 | the parser does not read this type of file |
| 429 | `rate_limit_exceeded`: see [Rate limits](#rate-limits) |
| 503 | the model is not there: see the codes below |
| 502 | the model server could not be reached or failed; see `docker logs` |

| 503 `code` | Meaning |
|:--|:--|
| `model_not_running` | not running; the message has the command that starts it |
| `model_starting` | still loading; try again after `Retry-After` seconds |
| `insufficient_memory` | does not fit, and no idle model may be stopped to make room |
| `model_not_available` | the model has not been fetched |
| `model_start_failed` | the start failed; see the gateway's log |
| `model_stop_failed` | the stop failed; see the gateway's log |
| `parser_busy` | every parse slot stayed taken: see [Document parsing](#limits) |
| `low_memory` | too little host memory to take on a page |

A server's own refusal (a prompt that is too long, say) keeps its status and message. A server that was not
reached, or answered with a temporary error, is tried three times; a slow answer is not asked for again, and
nothing is retried once a stream has started. `gateway.timeout_seconds` (600) is the longest silence allowed.

A client that closes its connection before the answer is complete has its request cancelled: the gateway closes
its own connection to the model server, which then stops working on it. A model start that the request had asked
for goes on.

Responses carry `x-request-id` (yours, if you send one), `x-gateway-model` (the entry that served),
`x-gateway-model-api-base`, `x-gateway-response-duration-ms` (to the first byte) and
`x-gateway-attempted-fallbacks` (how many fallbacks were tried).

## Traces and metrics

The gateway counts and times every request to a model on `/metrics`, and exports a trace span for each when
an OTLP endpoint is configured. Prompts and answers are left out of traces unless asked for. See
[Traces and metrics](observability.md).

## Access

The gateway listens on `127.0.0.1` (`gateway.host`); keep it there on a shared network. The model servers' own
ports have no key: anything that can reach them can use a running model, whatever the gateway requires. A
model on a [Unix socket](../README.md#servers-without-a-network) has no port: only your user can open its
socket.

### Keys

```bash
uv run python -m app.keys new ingest                    # use the models
uv run python -m app.keys new ops --scope admin         # and stop them
uv run python -m app.keys new prometheus --scope metrics
```

Each writes two lines to `.env`, readable by you only, and prints neither value: the key, as `AIE_KEY_<NAME>`
(`AIE_KEY_INGEST`), and its SHA-256 digest in `AIE_INFERENCE_KEY_HASHES`, which is all the gateway reads.
Restart the gateway, and send `Authorization: Bearer <key>`:

```bash
set -a; source .env; set +a
curl http://127.0.0.1:9100/v1/models -H "Authorization: Bearer $AIE_KEY_INGEST"
```

| Scope | Allows |
|:--|:--|
| `infer` | every endpoint but `/model/stop` |
| `admin` | every endpoint |
| `metrics` | `/metrics` and `/metrics/{entry}` only |

- Once any key is set, every request needs one, except `/health/liveliness` and `/health/readiness`. A missing
  or wrong key is a 401, a key without the scope a 403.
- `GATEWAY_API_KEY`, a plain key you choose, still works and has the `admin` scope. The [UI](../README.md#running-the-ui)
  sends it, so set it too if you use the UI.
- To withdraw a key, delete its entry from `AIE_INFERENCE_KEY_HASHES` and its `AIE_KEY_` line, and restart.
- **Without a key** the gateway answers only connections to a loopback address, and it does not start on any
  other address. `gateway.require_auth: true` makes it refuse to start without a key on loopback too.

**Set a key if anything else runs on this machine.** Without one, any program here can make the gateway start
models, since every model has `auto_start`, and stop any of them.

### Rate limits

A key can be held to a number of requests and of tokens per minute, listed by its label in
`config/models.yaml`. A label that is not listed is unlimited, and so is a gateway without keys.

```yaml
gateway:
  rate_limits:
    ingest: {requests_per_minute: 120, tokens_per_minute: 250000}
    gateway-api-key: {requests_per_minute: 60}   # the label of GATEWAY_API_KEY
```

Each allowance starts full and refills continuously, so a minute's worth can be used at once. Restarting the
gateway fills them again. The gateway warns at start about a label that no key has.

**Requests** to a model are counted as they arrive, whether or not they then succeed. Model lists, health,
metrics and stop requests are not counted.

**Tokens** are only known once the model has answered, so an estimate is held when a request arrives:

- the prompt, at about four characters a token, plus 1,024 for each image;
- for chat, completions and parsing, the longest answer it may get: `max_completion_tokens` or `max_tokens`
  (1,024 if neither is set), for each of `n` choices and each prompt of a batch. A parse request holds the
  parser's own limit, 8,744 unless its entry sets another, so allow about 10,000 tokens for each page in flight.

When the response ends, the estimate is replaced by the server's own count. A request that fails, or reaches no
model, costs no tokens. If the client leaves before the answer is complete, the estimated prompt and any pieces
already streamed are counted. Where a server reports no count, the estimate of the prompt stands.

A request expected to use more than a whole minute's allowance is let in when the allowance is full; what it
really uses is then taken, and later requests wait until that is made up. **Set `max_tokens` when tokens are
limited**: without it a request can write far more than the 1,024 held for it.

A refused request gets a 429 with `Retry-After` (seconds) and, for each limit the key has,
`X-RateLimit-Limit-Requests` / `-Tokens` and `X-RateLimit-Remaining-Requests` / `-Tokens`.

### Web pages

So that a page open in a browser cannot use the gateway:

- A request's `Host` must be `127.0.0.1`, `localhost`, `::1`, the address the gateway listens on, or a name in
  `gateway.allowed_hosts`; anything else is a 400. Add a name here if clients reach the gateway by another,
  for example through a proxy.
- A request with an `Origin` header (a browser sends one when a page posts to another site) is a 403 unless the
  origin is the gateway's own or in `gateway.allowed_origins`. The gateway sends no CORS headers.
