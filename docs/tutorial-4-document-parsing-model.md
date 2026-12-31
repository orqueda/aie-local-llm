# Tutorial 4: Serve a document-parsing model (Nemotron-3.5-Parse)

This walks through serving [`nvidia/Nemotron-3.5-Parse`](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
through vLLM as a standalone document-parsing service, and sending it a page image directly.

`docker/nemotron-parse/run.sh` hosts the model in its own container, and this tutorial calls it
directly; [the gateway](gateway.md#document-parsing) takes the image and builds this request itself. The server
has no network port: it listens on a [Unix socket](../README.md#servers-without-a-network) that only your
user can open. It's a small
vision-language model (BF16 weights are ~2.5 GB, far smaller than the embed/rerank pair) that reads a
page image and returns its content as text/markdown. It's served through the plain chat-completions API
(`/v1/chat/completions`), not the optional `/v1/parse` endpoint, which isn't guaranteed enabled.

## 0. Prerequisites

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
uv sync             # the launch script runs through uv
```

Set an HF token so the download is authenticated. Copy `.env.example` to `.env` and fill in `HF_TOKEN`
there (never export a token directly on the command line, where it would land in shell history):

```bash
[ -f .env ] || cp .env.example .env   # keeps an existing .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

The download step below loads the repo-root `.env` itself — no need to export the token in your shell.
The model server is not given it.

## 1. Launch vLLM with this model

```bash
cd aie-local-llm
uv run python -m app.aux_models fetch parse   # once: the image and the weights
bash docker/nemotron-parse/run.sh
```

This model is pinned to its own image tag (`v0.33.0`; the embedder and reranker use `v0.34.0`, the chat
engines `v0.32.0` or their own); its settings are the `parse` entry in `config/models.yaml`. The script returns when the
server answers. To check:

```bash
SOCK=~/.cache/aie-local-llm-sockets/parse/server.sock   # the server's socket; it has no port
until curl -s -o /dev/null -w '%{http_code}' --unix-socket "$SOCK" http://localhost/health | grep -q 200; do
  sleep 3
done
echo "Parser is ready"
docker ps --filter name=aie-local-llm-parse --format '{{.Names}} {{.Ports}}'   # no port listed
```

If it doesn't come up, check the logs: `docker logs aie-local-llm-parse`.

The script also turns on speculative decoding with the small draft model that ships in the model's
repository (`dflash2/`), which made parsing about 1.4 to 3.6 times faster here with the same text output.
`NEMOTRON_PARSE_DRAFT_TOKENS` sets the number of tokens drafted per step (default 16, up to 32); set it to
`0` to turn the draft off. `fetch` downloads the draft with the model.

> **Memory note:** `--gpu-memory-utilization` is a fraction of this box's *entire* unified memory pool,
> not of this model's own (small) size. The catalogue gives the parser `gpu_gib: 4.9`, a fraction of 0.04
> here, deliberately much lower than the chat models' (about 0.29 for Qwen3.5-9B) or the embedder's and
> reranker's (about 0.2): a "normal" value like `0.15` reserves a KV-cache budget that inflates this model's
> measured usage to ~18 GB. At 0.04 it measured ~3.4 GB at rest and ~4.1 GB under load. The draft model
> needs a fraction above `0.03`. Check the real number with
> `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`.

## 2. Parse a page image

This needs an actual image to send. Generate a small synthetic one (no real documents needed) using the
vLLM image's own Python/Pillow:

```bash
mkdir -p /tmp/nemotron-parse-test
docker run --rm -v /tmp/nemotron-parse-test:/out --entrypoint python3 \
  vllm/vllm-openai:v0.33.0@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e \
  -c "
from PIL import Image, ImageDraw
img = Image.new('RGB', (400, 120), color='white')
draw = ImageDraw.Draw(img)
draw.text((20, 40), 'Invoice Total: 42.50 USD', fill='black')
img.save('/out/invoice.png')
"
```

Send it with the model's task prompt. This model takes a string of control tokens, not a chat
instruction, and the text part goes **before** the image:

```bash
uv run python - <<'PY'
import base64, pathlib

import httpx

sock = pathlib.Path.home() / ".cache/aie-local-llm-sockets/parse/server.sock"
img_b64 = base64.b64encode(pathlib.Path("/tmp/nemotron-parse-test/invoice.png").read_bytes()).decode()
prompt = "</s><s><predict_bbox><predict_classes><output_markdown><predict_text_in_pic>"
payload = {
    "model": "nvidia/Nemotron-3.5-Parse",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        ],
    }],
    "temperature": 0,
    "top_k": 1,
    "repetition_penalty": 1.0,
    "skip_special_tokens": False,
    "max_tokens": 8744,
}
with httpx.Client(transport=httpx.HTTPTransport(uds=str(sock)), timeout=600) as client:
    print(client.post("http://localhost/v1/chat/completions", json=payload).text)
PY
```

`choices[0].message.content` is the raw output: the page text together with box tokens
(`<x_…><y_…>`) and class tokens (`<class_…>`). To turn it into clean markdown, HTML or JSON, use the
postprocessing helpers in the [model repository](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
(`postprocessing.py` and `nemotron_parse/`). Check `choices[0].finish_reason`: `"length"` means the
page was cut off.

The request uses `repetition_penalty: 1.0`. The model card suggests 1.1 to stop the model looping, but in
our tests 1.1 also dropped lines that repeat on a page. If a page comes back looping or cut off, try 1.1.

For text only, without boxes or classes, use this prompt instead:
`</s><s><no_bbox><no_classes><output_plain><predict_text_in_pic>`.

## 3. Clean up

```bash
bash docker/stop.sh
rm -rf /tmp/nemotron-parse-test
```

```bash
uvx --from 'huggingface_hub[cli]' hf cache ls
uvx --from 'huggingface_hub[cli]' hf cache rm model/nvidia/Nemotron-3.5-Parse --yes
```

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `docker logs` shows a CUDA OOM during model load | Another engine/model container is still running and holding memory | `docker ps` / `bash docker/stop.sh`, then retry |
| `/health` never returns 200 | Model still loading | `docker logs -f aie-local-llm-parse` and wait |
| Measured GPU memory is far above the ~3-4 GB expected | `--gpu-memory-utilization` set too high for this box's unified memory pool (see the note in step 1) | Lower `NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION` and relaunch |
| Server fails to load with an architecture/trust error | Image predates this model, or `--trust-remote-code` was removed from the entry's flags | Keep `--trust-remote-code` in `config/models.yaml`; pull a newer `vllm/vllm-openai` tag if needed |
| `docker logs` shows "sending unauthenticated requests to the HF Hub" | `HF_TOKEN` isn't set in `.env` | Set it in `.env` (see step 0), then `bash docker/stop.sh` and relaunch |
| `finish_reason` is `"length"` | The output did not fit, or it is looping | Send `max_tokens: 8744` (step 2); if it is looping, try `repetition_penalty: 1.1` |
| The container exits and logs `KV cache is needed, which is larger than the available KV cache memory` | Memory fraction too low for the draft model | Keep `NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION` at `0.04` or more, or set `NEMOTRON_PARSE_DRAFT_TOKENS=0` |
| Response contains unrelated text, or doesn't match the page | A chat instruction was sent instead of the task prompt, the image came before the text, or sampling was on | Send the request exactly as in step 2 |

## Next step

See [Tutorial 2](tutorial-2-embedding-model.md) and [Tutorial 3](tutorial-3-reranking-model.md) for the
embedder and reranker, or [Tutorial 5](tutorial-5-run-everything-together.md) for running the LLM,
embedder, reranker, and parser all at once.
