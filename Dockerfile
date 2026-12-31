FROM ubuntu:26.04

ARG COMFYUI_VERSION=0.50.0

# Prevents prompts from packages asking for user input during installation
ENV DEBIAN_FRONTEND=noninteractive
# Prefer binary wheels over source distributions for faster pip installations
ENV PIP_PREFER_BINARY=1
# Prevent pip from asking for confirmation during uninstall steps in custom nodes
ENV PIP_NO_INPUT=1
# Keep package caches out of the image layers
ENV PIP_NO_CACHE_DIR=1 UV_NO_CACHE=1
# Ensures output from python is printed immediately to the terminal without buffering
ENV PYTHONUNBUFFERED=1
# Read by the NVIDIA container runtime to select the GPUs and driver libraries it injects
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
# Makes the runpod SDK stop the worker on an older driver before it takes a job
ENV RUNPOD_MIN_CUDA_VERSION=13.0

# Installing openssh-server generates SSH host keys. They are removed so that
# containers do not share them; start.sh generates new ones at boot.
# mesa-vulkan-drivers is what ComfyUI's GLSL shader nodes render with.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    python3.14 \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    mesa-vulkan-drivers \
    ffmpeg \
    openssh-server \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*

# comfy-cli installs ComfyUI and custom node packages into $VIRTUAL_ENV. If it is
# unset, comfy-cli creates a second environment in /comfyui/.venv, and ComfyUI,
# which start.sh runs from /opt/venv, does not find those packages.
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# The torch wheels on PyPI bundle CUDA 13.2, so the base image needs no CUDA of
# its own. They need NVIDIA driver 580 or newer, i.e. a host that reports CUDA
# 13.0 or newer.
#
# The files removed below are never used on a single-GPU worker. Their packages
# stay registered, because pip would otherwise install them again as dependencies
# of torch. Without triton, which ComfyUI imports at every start, torch.compile
# does not work; it would also need a C compiler that this image does not have.
RUN --mount=from=ghcr.io/astral-sh/uv:0.14.0,source=/uv,target=/usr/local/bin/uv \
    uv venv --python 3.14 /opt/venv \
    && uv pip install pip setuptools wheel uv==0.14.0 comfy-cli==1.33.0 \
       torch==2.16.0 torchvision==0.29.2 torchaudio==2.11.1 \
    && cd /opt/venv/lib/python3.14/site-packages \
    && rm -rf triton torch/include torch/bin/protoc* /opt/venv/bin/ruff \
       nvidia/nvshmem/lib/*.bc nvidia/nvshmem/lib/*.a nvidia/nccl/lib/libnccl_device.* \
       nvidia/cu13/lib/libcusolverMg.so.* imageio_ffmpeg/binaries/ffmpeg-*

# comfy-cli only prints a warning if ComfyUI-Manager cannot be installed, and
# "comfy node install" needs its cm_cli module.
#
# Removed: preview media, help pages and source maps of the web UI, the AMD
# backend, and alembic. ComfyUI needs alembic only for --enable-assets, but loads
# its whole database code at every start if it is there.
RUN comfy --skip-prompt --workspace /comfyui install \
      --version "${COMFYUI_VERSION}" --nvidia --skip-torch-or-directml \
    && python -c "import cm_cli" \
    && uv pip uninstall alembic comfyui-embedded-docs \
    && cd /opt/venv/lib/python3.14/site-packages \
    && rm -rf /comfyui/.git /comfyui/user/__manager/cache \
       comfyui_workflow_templates_media_*/templates comfy_kitchen/backends/hip/_C.abi3.so \
    && find comfyui_frontend_package/static -name '*.map' -delete

# Importing the packages once stores their bytecode, which uv does not generate
COPY requirements.txt /
RUN uv pip install -r /requirements.txt \
    && python -c "import requests, websocket, runpod.serverless.worker; from runpod.serverless.utils import rp_upload; rp_upload.get_boto_client({'endpointUrl': 'https://bucket.s3.us-east-1.amazonaws.com', 'accessId': 'x', 'accessSecret': 'x'})"

COPY src/extra_model_paths.yaml /comfyui/
COPY src/worker_startup.py src/save_jpeg.py /comfyui/custom_nodes/
COPY src/comfyui_main.py /

# Custom nodes, models and input files go here

# Start ComfyUI once, on the CPU, so that a dependency that breaks its startup
# fails the build instead of surfacing as "server not reachable" on a worker.
# A node that cannot be imported fails it as well, because ComfyUI only logs that.
# This also stores the bytecode of everything it imports, and the list of files
# that start.sh reads ahead.
RUN WRITE_STARTUP_FILES=/startup_files.txt \
    timeout 300 python /comfyui_main.py --quick-test-for-ci --cpu > /tmp/startup.log 2>&1; \
    result=$?; cat /tmp/startup.log; \
    ! grep "IMPORT FAILED" /tmp/startup.log && rm /tmp/startup.log && exit $result

# At its default level, DEBUG, the runpod SDK logs every result, and with it the
# links to the images
ENV RUNPOD_LOG_LEVEL=INFO
# Not every S3-compatible service accepts the checksums that boto3 adds by default
ENV AWS_REQUEST_CHECKSUM_CALCULATION=when_required

COPY --chmod=755 src/start.sh /
COPY src/network_volume.py handler.py test_input.json /

CMD ["/start.sh"]
