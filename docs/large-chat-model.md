# Chat models that run alone

The `chat` service in `config/aux-models.yaml` starts one of three models on its own: stop the other services,
use it, then start them again. All three are under Apache 2.0.

| Profile | Model | Weights | Use it for |
|:--|:--|--:|:--|
| `gpt-oss-120b` (default) | [`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b), MXFP4 | about 61 GiB | the stronger model |
| `gemma-4-26b` | [`nvidia/Gemma-4-26B-A4B-NVFP4`](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) | about 18 GiB | many requests at once (see below) |
| `qwen3.8-27b` | [`nvidia/Qwen3.8-27B-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | about 20 GiB | long prompts, up to 262,144 tokens |

With 8 to 24 requests in flight Gemma produced 1.5 to 1.8 times as many output tokens per second as
gpt-oss. For one request at a time it was no faster. Figures: [Benchmarking](benchmarking.md).

## Before the first start

The first `up chat` downloads the gpt-oss weights, 65 GB, into the Hugging Face cache. The repository holds two
other copies of them (`original/`, `metal/`), which the launcher skips, and it then starts the server with
`HF_HUB_OFFLINE=1`. Started any other way, vLLM downloads `original/` as well: another 65 GB.

The model's chat format also needs a vocabulary file, `o200k_base.tiktoken`. The launcher downloads it once
into `~/.cache/aie-local-llm` and checks it against its recorded checksum.

The Gemma weights (about 19 GB) are downloaded by vLLM itself on the first start. If that takes longer than
the launcher's 600 s wait, the server keeps starting; `--timeout` waits longer.
The Qwen3.8 weights (about 22 GB) are downloaded the same way.

## Switch to it and back

```bash
# 1. Stop the other services (every engine and hosted model of this project).
bash docker/stop.sh

# 2. Start one. Returns once the server answers on 127.0.0.1:8000.
uv run python -m app.aux_models up chat                        # gpt-oss-120b, about 8 to 9 minutes
uv run python -m app.aux_models up chat --profile gemma-4-26b  # Gemma, about 4 minutes
uv run python -m app.aux_models up chat --profile qwen3.8-27b  # Qwen3.8, about 6 to 7 minutes

# ... use it ...

# 3. Stop it (whichever model).
uv run python -m app.aux_models down chat

# 4. Start the other services again, for example as in Tutorial 5.
uv run python -m app.aux_models up all
```

`up chat` refuses to start unless the host has at least 0.7 of its memory available (85 GiB on a 128 GB DGX
Spark), and names the containers to stop. `up all` never starts it. The settings are the `chat` service in
`config/aux-models.yaml`; `CHAT_GPU_MEMORY_UTILIZATION`, `CHAT_MAX_MODEL_LEN` (default 32,768) and
`CHAT_PORT` override them. Do not start other services while it is running.

## What a client sends to gpt-oss

Call the server directly, at `http://127.0.0.1:8000/v1/chat/completions`. The gateway forwards only the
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

To reach the model through the gateway, set the `openai/gpt-oss-120b` entry in `config/engines.yaml` to
`enabled: true` and the other `vllm` entries to `enabled: false`.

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

The context is 32,768 tokens like the other two. For longer prompts, raise it when starting:

```bash
CHAT_MAX_MODEL_LEN=262144 uv run python -m app.aux_models up chat --profile qwen3.8-27b
```

Speed and engine comparisons for this model, measured with a smaller memory fraction, are in
[Benchmarking](benchmarking.md#results-qwen38-27b-on-dgx-spark-november-2026).

## Checking and timing them

```bash
uv run python bench/chat_check.py checks --model openai/gpt-oss-120b \
  --label gpt-oss-120b-checks --container aie-local-llm-vllm
uv run python bench/chat_check.py perf --model openai/gpt-oss-120b \
  --label gpt-oss-120b-perf-1k --container aie-local-llm-vllm --prompt-tokens 1000

# Gemma: thinking is a switch, so the JSON and repeatability checks run with it off and on.
uv run python bench/chat_check.py checks --thinking-switch --model nvidia/Gemma-4-26B-A4B-NVFP4 \
  --label gemma-4-26b-checks --container aie-local-llm-vllm-gemma-4-26b

# Qwen3.8 has the same switch.
uv run python bench/chat_check.py checks --thinking-switch --model nvidia/Qwen3.8-27B-NVFP4 \
  --label qwen3.8-27b-checks --container aie-local-llm-vllm-qwen3.8-27b
```

`checks` uses synthetic data and reports whether JSON-schema output holds with 1, 8 and 24 requests in
flight (with the reasoning outside the content), whether reasoning effort changes the output length,
whether temperature 0 repeats the same verdict, and whether any output is garbled. Measured figures are in
[Benchmarking](benchmarking.md).
