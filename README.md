# worker-comfyui

Runs [ComfyUI](https://github.com/Comfy-Org/ComfyUI) workflows as a Runpod serverless endpoint: the request carries a workflow, the response carries the generated images as base64 or as S3 links.

This is a modified version of https://github.com/runpod-workers/worker-comfyui, modified since December 2026. Licensed under [AGPL-3.0](LICENSE).

## Build

```bash
docker build --platform linux/amd64 -t worker-comfyui:dev .
```

- The image contains no models. See [Models](#models).
- Versions are pinned in the `Dockerfile` (Ubuntu, comfy-cli, PyTorch, `COMFYUI_VERSION`) and in `requirements.txt`. The packages these depend on, such as `transformers`, are not pinned: a build without cache takes their newest compatible version. The build starts ComfyUI once on the CPU, so it fails if one of them breaks the startup or if a node cannot be imported.

### On GitHub

Under **Actions** > **image** > **Run workflow**, GitHub runs the tests, builds the image and pushes it to `ghcr.io/<owner>/<repository>`, tagged with the run number and `latest`. Layers that did not change are reused. Select the `no-cache` option from time to time to update the packages that are not pinned.

The package is private at first. Make it public in its settings on GitHub, or add a GitHub token with `read:packages` as registry credentials on Runpod.

### Deploy

Push the image to a registry and create a Runpod serverless endpoint from it, with the endpoint's minimum CUDA version set to 13.0: PyTorch in the image is built for CUDA 13 and needs NVIDIA driver 580 or newer. At startup, `runpod` stops a worker that has less than 4 GB of free memory or less than 10 % free container disk.

## Run locally

This needs an NVIDIA GPU (driver 580 or newer) and the NVIDIA Container Toolkit. Without a working GPU ComfyUI exits at startup and every request fails; the container log says why.

```bash
docker compose up
```

- Worker API: http://localhost:8000 (opens interactive API docs). ComfyUI: http://localhost:8188.
- Compose only starts the local `worker-comfyui:dev` image and never builds or pulls it. Build it first, and rebuild after every change to `handler.py`, `requirements.txt` or `src/`.
- `./data/runpod-volume` is mounted as `/runpod-volume`, so put models in `./data/runpod-volume/models/`. Generated images are written to `./data/comfyui/output`.

## API

`/runsync` waits for the result. `/run` returns a job ID to poll with `GET /status/<id>`; to be notified instead, add a `webhook` URL next to `input` in the request.

```bash
curl https://api.runpod.ai/v2/<endpoint_id>/runsync \
  -H "Authorization: Bearer <api_key>" \
  -H "Content-Type: application/json" \
  -d @test_input.json
```

Locally, send the same body to `http://localhost:8000/runsync` without the `Authorization` header. The local `/run` only stores the job; `POST /status/<id>` then runs it.

[`test_input.json`](test_input.json) is a complete request that needs no model: it uploads a small image and returns it with inverted colors.

### Input

| Field | Required | Description |
| --- | --- | --- |
| `input.workflow` | yes | The workflow in API format. In ComfyUI, choose `Workflow > Export (API)` and use the content of that file. |
| `input.images` | no | List of `{"name": "...", "image": "..."}`. `image` is base64, with or without a `data:` prefix, or an `https://` URL from which the worker downloads the image. Each image is uploaded to ComfyUI's input folder, so a Load Image node can use its `name`. A repeated name overwrites the earlier image. |
| `input.outputPath` | no | Folder in which S3 upload stores the images, below `BUCKET_ENDPOINT_URL`, for example `user-42/3f0c8a52-6c1e-4f0b-9d2e-8b7a5c4d1e90`. Made of letters, digits, `-`, `_` and `.`. The files keep the names that ComfyUI gives them, so use a new folder for every job: ComfyUI counts from 1 again on every new worker, and a file with the same name is overwritten. |
| `input.comfy_org_api_key` | no | Comfy.org key for ComfyUI's partner nodes (paid API nodes). Overrides `COMFY_ORG_API_KEY`, which must be set as well: the worker loads these nodes only if it is. |

- With `outputPath`, a client still finds the images if a webhook gets lost: it lists the files in that folder.

  ```json
  { "input": { "outputPath": "3f0c8a52-6c1e-4f0b-9d2e-8b7a5c4d1e90", "workflow": { } } }
  ```

- On a platform without the `input` wrapper, the request body is what `input` holds here: `{ "outputPath": "...", "workflow": { } }`. Pass it to `handler.py` as `handler({"id": job_id, "input": body})`.
- Runpod limits the request payload to 10 MB for `/run` and 20 MB for `/runsync`. Base64 input images count towards that, so pass large ones as a URL. For large results, use S3 upload.
- All image URLs are downloaded at the same time, with up to three attempts each. The job fails if one of them does not answer with status 200, is larger than 100 MB, or has not arrived after 45 seconds. Redirects are not followed. The URL is never logged, so it can contain a token. The worker opens any `https://` URL it gets, so send only URLs that your own backend creates, not ones that your users type in.
- Before queueing, the worker checks the model and image files named in the workflow's most common loader nodes and reports all missing ones in a single error.

### Output

```json
{
  "id": "sync-...",
  "status": "COMPLETED",
  "output": { "images": [{ "filename": "ComfyUI_00001_.png", "type": "base64", "data": "iVBORw0KGgo..." }] }
}
```

- `type` is `base64`, or `s3_url` when S3 upload is configured. `data` holds the image or the link.
- For smaller files, replace `SaveImage` in the workflow with `SaveImageJPEG`, a node of this image. It has the same inputs plus `quality` (1 to 100, for example 92). At 92, a 4096x4096 image takes about 6 MB instead of 26 MB.
- `output.errors` lists problems that did not stop the job, such as one failed upload.
- Only files that a node saves under its `images` output are returned. Previews and other outputs, such as audio, are skipped. If nothing is left, `output` is `{"status": "success_no_images", "images": []}`.
- A failed job returns `{"id": "...", "status": "FAILED", "error": "..."}`. Some errors also have a `details` list, for example with the message of the node that failed. The worker sends it to Runpod as `output.details`. The local API drops it, so look in the container log.

## Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `SERVE_API_LOCALLY` | `false` | `true` serves the worker API on port 8000 and makes ComfyUI reachable on port 8188. `docker-compose.yml` sets it. Without it, a container started outside Runpod runs `test_input.json` once and exits. |
| `COMFY_ORG_API_KEY` | none | Comfy.org key for ComfyUI's partner nodes (paid API nodes), used when the request has none. Without it these nodes are not loaded, which makes a cold start about 1 second faster. |
| `COMFY_LOG_LEVEL` | `INFO` | ComfyUI log level: `DEBUG`, `DETAIL`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |
| `COMFY_ARGS` | none | Extra [ComfyUI flags](https://docs.comfy.org/development/comfyui-server/startup-flags), separated by spaces. |
| `JOBS_PER_WORKER` | `1` | Jobs a worker takes at the same time. ComfyUI still runs one at a time, but with `3` the next one starts while the last result is uploading, which saves the upload time plus about 0.5 seconds per job. This only helps while jobs are queued and is meant for jobs that take seconds: a job that waits in a worker cannot move to a free one, the wait counts towards its execution timeout, and if ComfyUI crashes, all jobs in the worker fail. |
| `NETWORK_VOLUME_DEBUG` | `false` | `true` logs a report about the network volume for every job. |
| `PUBLIC_KEY` | none | SSH public key. If set, an SSH server starts on port 22 (user `root`). Expose that port to reach it. |
| `COMFY_API_AVAILABLE_INTERVAL_MS` | `50` | Pause between checks while waiting for ComfyUI to start. |
| `COMFY_API_AVAILABLE_MAX_RETRIES` | `0` | Limit for those checks, where `0` means 500. Only used if `/tmp/comfyui.pid` is missing; `start.sh` writes that file, so normally the worker waits for as long as ComfyUI is running. |
| `WEBSOCKET_RECONNECT_ATTEMPTS` | `5` | Reconnect attempts when the connection to ComfyUI drops during a job. |
| `WEBSOCKET_RECONNECT_DELAY_S` | `3` | Seconds between those attempts. |
| `WEBSOCKET_TRACE` | `false` | `true` logs every websocket frame. |
| `RUNPOD_LOG_LEVEL` | `INFO` | Log level of the `runpod` SDK: `DEBUG`, `INFO`, `WARN` or `ERROR`. `DEBUG` logs every result, including the links to the images. |
| `BUCKET_ENDPOINT_URL` | none | Turns on S3 upload. Include the bucket name: `https://<bucket>.<account_id>.r2.cloudflarestorage.com` for Cloudflare R2, `https://<bucket>.s3.<region>.amazonaws.com` for Amazon S3. |
| `BUCKET_ACCESS_KEY_ID` | none | Access key with `s3:PutObject` and, for the returned links to work, `s3:GetObject`. |
| `BUCKET_SECRET_ACCESS_KEY` | none | Secret for that key. |

S3 upload needs all three `BUCKET_*` variables. Images are stored in the folder `outputPath` of the request, or else in `<MM-YY>/<job id>`, and the returned links expire after 7 days. The log shows the size and duration of each upload, but not the link.

The GPU is billed during the upload, so keep the bucket close to the workers. With R2, turn on [Local Uploads](https://developers.cloudflare.com/r2/buckets/local-uploads/) in the bucket's settings if they are in different regions. It is free, and in Cloudflare's test, uploads from North America to a bucket in Asia-Pacific took 0.5 instead of 2 seconds. Buckets with a jurisdiction, such as the EU, do not support it.

## Models

On a cold start, reading the models takes much longer than everything else, so where they are stored matters most. While ComfyUI is still starting, the worker already reads the files that the first job needs into memory.

### Runpod model cache (fastest)

Set a Hugging Face repository as the **Model** of the endpoint. Runpod keeps it on the host's local disk and does not bill the download. ComfyUI finds the files if the repository has ComfyUI's folders at its top level or in `split_files/`:

```text
diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
vae/minimax_h3_image_vae_fp16.safetensors
```

Runpod downloads the whole repository, so use one that holds only the files your workflows name. With a cached model, the worker starts ComfyUI with `--fast-disk`, which skips the copy of the models in RAM: on a 24 GB GPU, a cold MiniMax H3 Image request (49 GB of models) took 17 instead of 26 to 31 seconds. For models in the image, set `COMFY_ARGS=--fast-disk` yourself.

### Network volume

Attach the volume to the endpoint, which limits its workers to the volume's data center. Workers mount it at `/runpod-volume` and read models from `/runpod-volume/models/<folder>/`. The folders have the same names as in ComfyUI's own `models` directory, for example `checkpoints`, `diffusion_models`, `text_encoders`, `vae` and `loras`. [`src/extra_model_paths.yaml`](src/extra_model_paths.yaml) lists all of them.

- Create only the folders you need. Custom nodes are not loaded from the volume.
- A Pod mounts the same volume at `/workspace` by default, so copy models to `/workspace/models/` there.
- If a model is not found, set `NETWORK_VOLUME_DEBUG=true` and send any request. The log then shows whether the volume is mounted, which files each folder holds and which folders ComfyUI does not read.

### In the image

See the next section. This also reads from the host's local disk, but every host has to pull the larger image before its first start.

## Custom nodes, models and input files

Add them to the `Dockerfile` at the marked place. The build step after it starts ComfyUI once, which also prepares custom nodes for a fast start:

```dockerfile
RUN comfy --workspace /comfyui node install --exit-on-fail --mode=remote comfyui-kjnodes

RUN comfy --workspace /comfyui model download \
    --url https://huggingface.co/latent-consistency/lcm-lora-sdxl/resolve/main/pytorch_lora_weights.safetensors \
    --relative-path models/loras \
    --filename lcm-lora-sdxl.safetensors

COPY input/ /comfyui/input/
```

- `comfy node install` takes names from https://registry.comfy.org or Git URLs. If a node fails to import, see the compatibility notes in [AGENTS.md](AGENTS.md).
- For a gated Hugging Face file, start the instruction with `RUN --mount=type=secret,id=HF_API_TOKEN,env=HF_API_TOKEN` and build with `--secret id=HF_API_TOKEN`. This keeps the token out of the image.
- `COPY` needs an `input/` folder next to the `Dockerfile`. Workflows can load its files by name.

## Tests

This needs Python 3.11 or newer.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m unittest discover tests/
```

Keep the name `venv`, because that is what `.gitignore` covers. ComfyUI is mocked, so the tests need no GPU. To run one class: `python -m unittest tests.test_handler.TestValidateWorkflowModels`.
