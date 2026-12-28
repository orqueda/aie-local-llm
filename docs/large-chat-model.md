# Larger chat models

`config/models.yaml` lists three larger chat models, each with its own port. Start the ones you need by name.
They can run beside other models if they fit, which the launcher checks before each start. All three are
under Apache 2.0.

| Name | Port | Model | Weights | Planned memory, GPU + host | Use it for |
|:--|--:|:--|--:|--:|:--|
| `gpt-oss-120b` | 8003 | [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b), MXFP4 | about 61 GiB | 75 + 10 GiB | the stronger model |
| `gemma-4-26b` | 8004 | [`nvidia/Gemma-4-26B-A4B-NVFP4`](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) | about 18 GiB | 30 + 8 GiB | many requests at once (see below) |
| `qwen3.8-27b` | 8005 | [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | about 20 GiB | 32 + 8 GiB | a general model with tool calls |
| `qwen3.8-27b-long` | 8006 | the same | about 20 GiB | 42 + 8 GiB | prompts up to 262,144 tokens |

The Gemma figure has been measured at this size, running beside `qwen3.5-9b`
([Benchmarking](benchmarking.md#two-chat-models-side-by-side-december-2026)). It leaves room for 7 requests
of 32,768 tokens at once, so give it more with `--memory` if many long requests arrive together. The other
figures are estimates: those models have not been started at these sizes. The single-model measurements in
[Benchmarking](benchmarking.md) used a memory fraction of 0.7 (about 85 GiB), which you get with
`--memory 85`.

With 8 to 24 requests in flight Gemma produced 1.5 to 1.8 times as many output tokens per second as
gpt-oss. For one request at a time it was no faster. Figures: [Benchmarking](benchmarking.md).

## Before the first start

The first `up gpt-oss-120b` downloads the gpt-oss weights, 65 GB, into the Hugging Face cache. The repository holds two
other copies of them (`original/`, `metal/`), which the launcher skips, and it then starts the server with
`HF_HUB_OFFLINE=1`. Started any other way, vLLM downloads `original/` as well: another 65 GB.

The model's chat format also needs a vocabulary file, `o200k_base.tiktoken`. The launcher downloads it once
into `~/.cache/aie-local-llm` and checks it against its recorded checksum.

The Gemma weights (about 19 GB) are downloaded by vLLM itself on the first start. If that takes longer than
the launcher's 600 s wait, the server keeps starting; `--timeout` waits longer.
The Qwen3.8 weights (about 22 GB) are downloaded the same way.

## Start and stop

```bash
# Would it fit beside what is running?
uv run python -m app.aux_models check gpt-oss-120b

# Start one. Returns once the server answers on its port.
uv run python -m app.aux_models up gpt-oss-120b       # 127.0.0.1:8003, about 8 to 9 minutes
uv run python -m app.aux_models up gemma-4-26b        # 127.0.0.1:8004, about 4 minutes
uv run python -m app.aux_models up qwen3.8-27b        # 127.0.0.1:8005, about 6 to 7 minutes

# ... use it ...

# Stop it.
uv run python -m app.aux_models down gpt-oss-120b
```

The times are from starts at the larger memory fraction. A model that does not fit is refused; `check` and
the refusal name what would have to stop, or use `bash docker/stop.sh` to stop everything first. The
`CHAT_PORT`, `CHAT_MAX_MODEL_LEN` and `CHAT_GPU_MEMORY_UTILIZATION` variables override the file, as do
`--port`, `--max-model-len` and `--memory`.

## What a client sends to gpt-oss

Call the server directly, at `http://127.0.0.1:8003/v1/chat/completions`. The gateway forwards only the
messages, `temperature`, `max_tokens` and `stream`.

```json
{
  "model": "openai/gpt-oss-120b",
  "messages": [{"role": "user", "content": "Is 91 a prime number? Answer as JSON."}],
  "temperature": 0,
  "reasoning_effort": "low",
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "answer",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"prime": {"type": "boolean"}},
        "required": ["prime"],
        "additionalProperties": false
      }
    }
  }
}
```

- `reasoning_effort` is `low`, `medium` or `high`. Higher effort gives longer reasoning and slower replies.
- The reasoning is returned in `message.reasoning`, apart from `message.content`. It counts towards
  `max_tokens`, so leave room for it.

The gateway routes to any of these models once it runs: send its model id, or its name from the table. The
two Qwen3.8 entries serve the same id, so use the name to pick one.

## What a client sends to Gemma

The same request shape, with `"model": "nvidia/Gemma-4-26B-A4B-NVFP4"`. Thinking is **off** unless a request
turns it on:

```json
{"chat_template_kwargs": {"enable_thinking": true}}
```

- With thinking off, replies are short and fast, but a sum in several steps can come out wrong. Turn it on for
  questions that need working out.
- `reasoning_effort` only switches thinking on: `low`, `medium` and `high` give about the same length.
- As with gpt-oss, the reasoning is returned in `message.reasoning` and counts towards `max_tokens`.

## What a client sends to Qwen3.8

The same request shape, with `"model": "nvidia/Qwen3.8-27B-NVFP4"`. As with Gemma, thinking is **off** unless a
request sends `{"chat_template_kwargs": {"enable_thinking": true}}`, and the reasoning is returned in
`message.reasoning`. Tool calls work (`tools`, `tool_choice`). The server is text only.

With thinking off, a sum answered in a single short reply can be wrong. Turn it on for questions that need
working out.

The context of `qwen3.8-27b` is 32,768 tokens, like the other two models'. For longer prompts, start
`qwen3.8-27b-long` instead (262,144 tokens, port 8006).

Speed and engine comparisons for this model, measured with a smaller memory fraction, are in
[Benchmarking](benchmarking.md#results-qwen38-27b-on-dgx-spark-november-2026).

## Checking and timing them

```bash
uv run python bench/chat_check.py checks --model openai/gpt-oss-120b \
  --base-url http://127.0.0.1:8003/v1 --label gpt-oss-120b-checks --container aie-local-llm-gpt-oss-120b
uv run python bench/chat_check.py perf --model openai/gpt-oss-120b \
  --base-url http://127.0.0.1:8003/v1 --label gpt-oss-120b-perf-1k --container aie-local-llm-gpt-oss-120b \
  --prompt-tokens 1000

# Gemma: thinking is a switch, so the JSON and repeatability checks run with it off and on.
uv run python bench/chat_check.py checks --thinking-switch --model nvidia/Gemma-4-26B-A4B-NVFP4 \
  --base-url http://127.0.0.1:8004/v1 --label gemma-4-26b-checks --container aie-local-llm-gemma-4-26b

# Qwen3.8 has the same switch.
uv run python bench/chat_check.py checks --thinking-switch --model nvidia/Qwen3.8-27B-NVFP4 \
  --base-url http://127.0.0.1:8005/v1 --label qwen3.8-27b-checks --container aie-local-llm-qwen3.8-27b
```

`checks` uses synthetic data and reports whether JSON-schema output holds with 1, 8 and 24 requests in
flight (with the reasoning outside the content), whether reasoning effort changes the output length,
whether temperature 0 repeats the same verdict, and whether any output is garbled. Measured figures are in
[Benchmarking](benchmarking.md).
