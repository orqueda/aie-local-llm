# Tutorial 4: Serve a document-parsing model (Nemotron-3.5-Parse)

This walks through serving [`nvidia/Nemotron-3.5-Parse`](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
through vLLM as a standalone document-parsing service, and sending it a page image directly.

Like the embedder and reranker in Tutorials 2 and 3, this isn't called by this repo's gateway —
`docker/nemotron-parse/run.sh` hosts the model on its own port (`127.0.0.1:8012`). It's a small
vision-language model (BF16 weights are ~2.5 GB, far smaller than the embed/rerank pair) that reads a
page image and returns its content as text/markdown. It's served through the plain chat-completions API
(`/v1/chat/completions`), not the optional `/v1/parse` endpoint, which isn't guaranteed enabled.

## 0. Prerequisites

```bash
nvidia-smi          # confirm the GPU is visible
docker --version    # confirm Docker + the NVIDIA Container Toolkit are set up
```

Set an HF token so the download is authenticated. Copy `.env.example` to `.env` and fill in `HF_TOKEN`
there (never export a token directly on the command line, where it would land in shell history):

```bash
cp .env.example .env
# edit .env and set HF_TOKEN=hf_xxx  # https://huggingface.co/docs/hub/en/security-tokens
```

`docker/nemotron-parse/run.sh` loads the repo-root `.env` itself and passes `HF_TOKEN` through to the
container automatically — no need to export it in your shell.

## 1. Launch vLLM with this model

```bash
cd aie-local-llm
bash docker/nemotron-parse/run.sh
```

This model needs a newer vLLM build than the other engines in this repo, so it's pinned to its own
image tag (`v0.33.0`, vs. `v0.32.0` elsewhere) — see the comment at the top of the script. Wait for it
to come up:

```bash
until curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8012/health | grep -q 200; do
  sleep 3
done
echo "Parser is ready"
docker ps --filter name=aie-local-llm-nemotron-parse --format '{{.Names}} {{.Ports}}'   # confirm 127.0.0.1, not 0.0.0.0
```

If it doesn't come up, check the logs: `docker logs aie-local-llm-nemotron-parse`.

> **Memory note:** `--gpu-memory-utilization` is a fraction of this box's *entire* unified memory pool,
> not of this model's own (small) size. The script's default (`0.03`) is deliberately much lower than
> the chat-engine scripts' (`0.4`) or the embed/rerank scripts' (`0.3`) — a "normal" value like `0.15`
> reserves a KV-cache budget that inflates this model's measured usage to ~18 GB, many times its actual
> ~2.8 GB footprint. Check the real number with
> `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` rather than assuming the
> fraction scales with model size.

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
import base64, json, pathlib, urllib.request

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
    "repetition_penalty": 1.1,
    "skip_special_tokens": False,
    "max_tokens": 8744,
}
req = urllib.request.Request(
    "http://127.0.0.1:8012/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
print(urllib.request.urlopen(req).read().decode())
PY
```

`choices[0].message.content` is the raw output: the page text together with box tokens
(`<x_…><y_…>`) and class tokens (`<class_…>`). To turn it into clean markdown, HTML or JSON, use the
postprocessing helpers in the [model repository](https://huggingface.co/nvidia/Nemotron-3.5-Parse)
(`postprocessing.py` and `nemotron_parse/`). Check `choices[0].finish_reason`: `"length"` means the
page was cut off.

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
| `/health` never returns 200 | Model still downloading/loading | `docker logs -f aie-local-llm-nemotron-parse` and wait |
| Measured GPU memory is far above the ~2-4 GB expected | `--gpu-memory-utilization` set too high for this box's unified memory pool (see the note in step 1) | Lower `NEMOTRON_PARSE_GPU_MEMORY_UTILIZATION` and relaunch |
| Server fails to load with an architecture/trust error | Image predates this model, or `--trust-remote-code` was dropped from `NEMOTRON_PARSE_EXTRA_ARGS` overrides | Don't override away `--trust-remote-code`; pull a newer `vllm/vllm-openai` tag if needed |
| `docker logs` shows "sending unauthenticated requests to the HF Hub" | `HF_TOKEN` isn't set in `.env` | Set it in `.env` (see step 0), then `bash docker/stop.sh` and relaunch |
| `finish_reason` is `"length"` | The output did not fit, or it is looping | Send `max_tokens: 8744` and `repetition_penalty: 1.1` (step 2) |
| Response contains unrelated text, or doesn't match the page | A chat instruction was sent instead of the task prompt, the image came before the text, or sampling was on | Send the request exactly as in step 2 |

## Next step

See [Tutorial 2](tutorial-2-embedding-model.md) and [Tutorial 3](tutorial-3-reranking-model.md) for the
embedder and reranker, or [Tutorial 5](tutorial-5-run-everything-together.md) for running the LLM,
embedder, reranker, and parser all at once.
