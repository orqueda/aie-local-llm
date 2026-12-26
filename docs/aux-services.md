# Auxiliary services: what a client sends

The embedder, reranker and document parser are called directly, not through the gateway. Start them with
`uv run python -m app.aux_models up <embed|rerank|parse|all>`; settings and profiles are in
`config/aux-models.yaml`. All ports are on `127.0.0.1`, with no authentication.

Which model a service starts is decided in this order:

1. **`--profile NAME`**: that profile's model and pinned revision. `NEMOTRON_<SERVICE>_MODEL` and
   `NEMOTRON_<SERVICE>_REVISION` are ignored, and a notice names each one that was set.
2. **`NEMOTRON_<SERVICE>_MODEL`**: a model that a profile lists selects that profile. Any other model runs
   with neither a profile's flags nor its pinned revision.
3. Otherwise, the service's default profile.

Without `--profile`, `NEMOTRON_<SERVICE>_REVISION` replaces the revision. The other `NEMOTRON_<SERVICE>_*`
variables (port, image, memory fraction, input length, draft tokens, extra arguments) apply in every case,
and `--port` overrides the port variable. With `up all --profile NAME`, a service that has no profile of that
name is treated as if `--profile` had not been given.

For all three:

- `model` is the checkpoint's own name (`GET /v1/models` shows it). There are no generic aliases, so a
  client can use the name in cache and index keys.
- A request longer than the input limit is refused with HTTP 400, not truncated.
- Figures for batch size and concurrency below are where throughput peaked in
  [Benchmarking](benchmarking.md); measured with one service under load at a time.

## Embedder, port 8010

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
- **Input limit:** 32,768 tokens per input. The model cards also describe image input, which has not been
  tested here; `--text-only` turns it off.
- **Do not mix vectors** from different checkpoints in one index.

| Profile | Model | Dimensions | Send | GPU memory to budget |
|:--|:--|--:|:--|--:|
| `reference` | `nvidia/Nemotron-3.5-Embed-8B-BF16` | 4096 | 16 per request, 4 in flight | 25 GB |
| `quality` | `nvidia/Nemotron-3.5-Embed-8B-NVFP4` | 4096 | 1 per request, 16 in flight | 18 GB |
| `fast-bf16` | `nvidia/Nemotron-3.5-Embed-1B-BF16` | 2048 | 16 per request, 4 in flight | 8 GB |
| `fast` | `nvidia/Nemotron-3.5-Embed-1B-NVFP4` | 2048 | 1 per request, 16 in flight | 6 GB |

## Reranker, port 8011

`POST /classify`, not `/score` or `/rerank`: the model card warns that those can mishandle image
placeholders.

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

| Profile | Model | Send | GPU memory to budget |
|:--|:--|:--|--:|
| `reference` | `nvidia/Nemotron-3.5-Rerank-8B-BF16` | 32 pairs in flight, or 8 per request, 4 in flight | 29 GB |
| `quality` | `nvidia/Nemotron-3.5-Rerank-8B-NVFP4` | 1 per request, 8 in flight | 18 GB |
| `fast-bf16` | `nvidia/Nemotron-3.5-Rerank-1B-BF16` | 32 per request, 4 in flight | 9 GB |
| `fast` | `nvidia/Nemotron-3.5-Rerank-1B-NVFP4` | 1 per request, 8 in flight | 6 GB |

## Parser, port 8012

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
