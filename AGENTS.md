<!-- Do not edit or remove this section -->
<!-- This document exists for non-obvious, error-prone shortcomings in the codebase, the model, or the tooling that an agent cannot figure out by reading the code alone. No architecture overviews, file trees, build commands, or standard behavior. When you encounter something that belongs here, first consider whether a code change could eliminate it and suggest that to the user. Only document it here if it can't be reasonably fixed. -->

---

## Non-obvious constraints

- **No hot-reload**: handler.py and the files in `src/` are copied into the Docker image at build time. Any change requires a full `docker build` before testing with docker-compose.
- **Platform mismatch**: Always build with `--platform linux/amd64` for Runpod deployment. Omitting this on ARM hosts (Apple Silicon) produces images that silently fail on Runpod.
- **No linter or formatter configured**: Follow PEP 8 by convention; there are no pre-commit hooks or CI lint checks.
- **ComfyUI-Manager is build-time only**: `comfy node install` needs the package, but `start.sh` does not pass `--enable-manager`, so ComfyUI never loads it. Custom nodes cannot be installed at runtime — they must be baked into the Docker image.
- **No `nvidia/cuda` base image**: Those images refuse to start on hosts that report an older CUDA version than their own tag, and Runpod hosts lag behind NVIDIA's releases (13.2 in December 2026, when 13.5 was current). PyTorch's wheels bring their own CUDA libraries.
- **Python version ceiling**: Use the newest version that ComfyUI's README recommends, not the newest one that exists. For ComfyUI 0.50.0 that is 3.14; with 3.15 it expects dependency and custom node problems.
- **Network volume mount point**: Models on a network volume must match the directory structure in `src/extra_model_paths.yaml`. The volume is expected at `/runpod-volume` with a `models/` subtree.

## Model type detection (for workflow parsing)

Node types map to model directories — this is ComfyUI domain knowledge, encoded as `MODEL_LOADER_NODES` in handler.py:

- `UpscaleModelLoader` → `upscale_models`
- `VAELoader` → `vae`
- `UNETLoader`, `UnetLoaderGGUF`, `Hy3DModelLoader` → `diffusion_models`
- `CLIPLoader`, `DualCLIPLoader`, `TripleCLIPLoader` → `text_encoders`
- `LoraLoader`, `LoraLoaderModelOnly` → `loras`

## Custom node compatibility

Some custom nodes have dependency conflicts that only surface at runtime:

- **No system-wide CUDA**: The image has only the CUDA and cuDNN libraries that PyTorch's wheels install into `/opt/venv`. Check this first when a node that uses onnxruntime-gpu or TensorRT falls back to the CPU or does not find `libcudnn`.
- **ComfyUI-BrushNet**: Requires `diffusers>=0.29.0`, `accelerate>=0.29.0,<0.32.0`, and `peft>=0.7.0`. Without these exact ranges, you get silent import errors.
- **Removed on purpose**: The Dockerfile deletes the files of `triton` (`torch.compile` and nodes such as KJNodes' PatchTritonVAE need it; restore it with `uv pip install --reinstall triton` plus the apt packages `gcc` and `python3.14-dev`), `alembic` (`--enable-assets` needs it) and the ffmpeg binary of `imageio-ffmpeg` (it falls back to the system's ffmpeg). Each one costs time at every start or space in the image.
- **General pattern**: When a custom node fails with import errors, check its dependency chain and pin versions in the Dockerfile with `uv pip install`.
