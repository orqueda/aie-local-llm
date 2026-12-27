# A large chat model that runs alone

[`openai/gpt-oss-120b`](https://huggingface.co/openai/gpt-oss-120b) (Apache 2.0, mixture of experts, MXFP4
weights, about 61 GiB) needs most of this machine's memory. Run it on its own: stop the other services,
use it, then start them again.

## Before the first start

The first `up chat` downloads the weights, 65 GB, into the Hugging Face cache. The repository holds two
other copies of them (`original/`, `metal/`), which the launcher skips, and it then starts the server with
`HF_HUB_OFFLINE=1`. Started any other way, vLLM downloads `original/` as well: another 65 GB.

The model's chat format also needs a vocabulary file, `o200k_base.tiktoken`. The launcher downloads it once
into `~/.cache/aie-local-llm` and checks it against its recorded checksum.

## Switch to it and back

```bash
# 1. Stop the other services (every engine and hosted model of this project).
bash docker/stop.sh

# 2. Start it. Returns once the server answers on 127.0.0.1:8000, after about 8 to 9 minutes.
uv run python -m app.aux_models up chat

# ... use it ...

# 3. Stop it.
uv run python -m app.aux_models down chat

# 4. Start the other services again, for example as in Tutorial 5.
uv run python -m app.aux_models up all
```

`up chat` refuses to start unless the host has at least 0.7 of its memory available (85 GiB on a 128 GB DGX
Spark), and names the containers to stop. `up all` never starts it. The settings are the `chat` service in
`config/aux-models.yaml`; `CHAT_GPU_MEMORY_UTILIZATION`, `CHAT_MAX_MODEL_LEN` (default 32,768) and
`CHAT_PORT` override them. Do not start other services while it is running.

## What a client sends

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

## Checking and timing it

```bash
uv run python bench/chat_check.py checks --model openai/gpt-oss-120b \
  --label gpt-oss-120b-checks --container aie-local-llm-vllm
uv run python bench/chat_check.py perf --model openai/gpt-oss-120b \
  --label gpt-oss-120b-perf-1k --container aie-local-llm-vllm --prompt-tokens 1000
```

`checks` uses synthetic data and reports whether JSON-schema output holds with 1, 8 and 24 requests in
flight (with the reasoning outside the content), whether reasoning effort changes the output length,
whether temperature 0 repeats the same verdict, and whether any output is garbled. Measured figures are in
[Benchmarking](benchmarking.md).
