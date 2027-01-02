# Auxiliary services: what a client sends

What the embedders, rerankers and document parser expect from a client that calls them directly.
[The gateway](gateway.md) builds these requests itself. Start the models with
`uv run python -m app.aux_models up NAME...` (`list` shows the names); settings are in `config/models.yaml`.
Each server listens on a [Unix socket](../README.md#servers-without-a-network),
`~/.cache/aie-local-llm-sockets/<name>/server.sock`; the requests below go to it, for example with
`curl --unix-socket`. With `up NAME --tcp` it publishes a port on `127.0.0.1` instead, with no
authentication.

Which model starts is decided in this order:

1. **A name on the command line** (`up embed-8b-nvfp4`): that entry's model, pinned revision and port.
   `NEMOTRON_<SERVICE>_MODEL` and `NEMOTRON_<SERVICE>_REVISION` are ignored, and a notice names each one
   that was set.
2. **`NEMOTRON_<SERVICE>_MODEL`**, with a `docker/nemotron-*/run.sh` script: a model that the file lists
   selects its entry, including that entry's port. Any other model runs with the service's shared settings,
   none of an entry's flags or pinned revision, and needs its memory stated (`--memory GIB` or
   `NEMOTRON_<SERVICE>_GPU_MEMORY_UTILIZATION`).
3. Otherwise, the script's default: `embed-8b`, `rerank-8b` or `parse`.

When no name is given, `NEMOTRON_<SERVICE>_REVISION` replaces the revision. The other `NEMOTRON_<SERVICE>_*`
variables (port, image, memory fraction, input length, draft tokens, extra arguments) apply in every case,
and `--port` overrides the port variable.

For all three:

- `model` is the checkpoint's own name (`GET /v1/models` shows it). A server has no generic aliases, so a
  client can use the name in cache and index keys. The gateway's aliases are a separate, gateway-only thing.
- A request longer than the input limit is refused with HTTP 400, not truncated.
- Figures for batch size and concurrency below are where throughput peaked in
  [Benchmarking](benchmarking.md); measured with one service under load at a time.

## Embedder

`POST /v1/embeddings`

```json
{
  "model": "nvidia/Nemotron-3.5-Embed-8B-BF16",
  "input": ["query: Which chip is in the DGX Spark?", "passage: The DGX Spark uses the GB10 chip."],
  "add_special_tokens": false
}
```

- **Prefix every input** with `query: ` or `passage: `. Without it the request succeeds but the vectors are
  wrong.
- **Escape control strings** in your own text: insert U+200C after each `[` and `<` (not in the prefix).
  `POST /v2/embed` with `input_type` `query` or `document` adds the prefix and escapes for you.
- **Output:** one L2-normalized vector per input, so a dot product is the cosine similarity.
- **Input limit:** 32,768 tokens per input.
- **Page images:** send them to `POST /v2/embed` as `image_url` blocks (`data:` URLs), or to `/v1/embeddings`,
  also through the gateway, as `messages`: a system message `passage:`, then a user message with the image.
  `--text-only` turns image input off. Tried only as a smoke test, on three synthetic pages: each of the four
  checkpoints ranked every page first for its own query.
- **Do not mix vectors** from different checkpoints in one index.

| Name | Port with `--tcp` | Model | Dimensions | Send | GPU memory to budget |
|:--|--:|:--|--:|:--|--:|
| `embed-8b` | 8010 | `nvidia/Nemotron-3.5-Embed-8B-BF16` | 4096 | 16 per request, 4 in flight | 26 GB |
| `embed-8b-nvfp4` | 8013 | `nvidia/Nemotron-3.5-Embed-8B-NVFP4` | 4096 | 1 per request, 16 in flight | 18 GB |
| `embed-1b` | 8014 | `nvidia/Nemotron-3.5-Embed-1B-BF16` | 2048 | 16 per request, 4 in flight | 8 GB |
| `embed-1b-nvfp4` | 8015 | `nvidia/Nemotron-3.5-Embed-1B-NVFP4` | 2048 | 1 per request, 16 in flight | 6 GB |

## Reranker

`POST /classify`, not `/score` or `/rerank`: the model card warns that those can mishandle image
placeholders. A document may be a page image (an `image_url` block), which all four checkpoints ranked
correctly in the same smoke test. The gateway's `/v1/rerank` takes text only, so images go to the server
itself.

```json
{
  "model": "nvidia/Nemotron-3.5-Rerank-8B-BF16",
  "messages": [
    {"role": "query", "content": [{"type": "text", "text": "What chip does the DGX Spark use?"}]},
    {"role": "document", "content": [{"type": "text", "text": "It is built around the GB10 chip."}]}
  ],
  "add_special_tokens": false,
  "use_activation": false
}
```

- **Output:** `data[0].probs[0]` is a raw logit, not a probability. Higher means more relevant. Compare it
  only between documents for the same query on the same checkpoint. It can move by about 0.02 between
  requests or restarts, so near ties can change order.
- **Several pairs in one request:** send `"input": [...]` instead of `messages`, with each pair already
  rendered by the model's chat template (`chat_template.jinja` in the model repository; the launcher also
  writes it to `docker/nemotron-rerank/.generated/`). Keep the two `false` flags.
- **Input limit:** 32,768 tokens per pair.

| Name | Port with `--tcp` | Model | Send | GPU memory to budget |
|:--|--:|:--|:--|--:|
| `rerank-8b` | 8011 | `nvidia/Nemotron-3.5-Rerank-8B-BF16` | 32 pairs in flight, or 8 per request, 4 in flight | 29 GB |
| `rerank-8b-nvfp4` | 8016 | `nvidia/Nemotron-3.5-Rerank-8B-NVFP4` | 1 per request, 8 in flight | 18 GB |
| `rerank-1b` | 8017 | `nvidia/Nemotron-3.5-Rerank-1B-BF16` | 32 per request, 4 in flight | 9 GB |
| `rerank-1b-nvfp4` | 8018 | `nvidia/Nemotron-3.5-Rerank-1B-NVFP4` | 1 per request, 8 in flight | 6 GB |

The launcher plans `rerank-8b` at 29 GiB, its peak with requests of 64 pairs. With smaller requests and the
other services busy it took about 22 GB; `--memory 22` plans it at that and leaves more room for others.

## Parser

`POST /v1/chat/completions`, one page image per request, the text part before the image:

```json
{
  "model": "nvidia/Nemotron-3.5-Parse",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"},
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
  ]}],
  "temperature": 0,
  "top_k": 1,
  "repetition_penalty": 1.0,
  "skip_special_tokens": false,
  "max_tokens": 8744
}
```

- **The prompt is a control-token string**, not an instruction. For plain text without boxes and classes use
  `</s><s><no_bbox><no_classes><output_plain><predict_text_in_pic>`.
- **Output** of the first prompt holds box and class tokens; the model repository has helpers to
  post-process them. Check `finish_reason`: a page cut off at the token limit is incomplete.
- **Input limit:** 16,384 tokens for prompt and output together.
- **Send** 8 to 16 pages in flight. Budget 4 GB of GPU memory.
- If a page repeats itself endlessly, try `repetition_penalty` 1.1; see
  [Tutorial 4](tutorial-4-document-parsing-model.md).
