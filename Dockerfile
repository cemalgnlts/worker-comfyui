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

# Installing openssh-server generates SSH host keys. They are removed so that
# containers do not share them; start.sh generates new ones at boot.
RUN apt-get update && apt-get install -y \
    ca-certificates \
    python3.14 \
    git \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    openssh-server \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /usr/local/bin/

# comfy-cli installs ComfyUI and custom node packages into $VIRTUAL_ENV. If it is
# unset, comfy-cli creates a second environment in /comfyui/.venv, and ComfyUI,
# which start.sh runs from /opt/venv, does not find those packages.
ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# The torch wheels on PyPI bundle CUDA 13.2, so the base image needs no CUDA of
# its own. They need NVIDIA driver 580 or newer, i.e. a host that reports CUDA
# 13.0 or newer.
RUN uv venv --python 3.14 /opt/venv \
    && uv pip install pip setuptools wheel comfy-cli==1.33.0 \
       torch==2.16.0 torchvision==0.29.2 torchaudio==2.11.1

# comfy-cli only prints a warning if ComfyUI-Manager cannot be installed, and
# "comfy node install" needs its cm_cli module.
RUN comfy --skip-prompt --workspace /comfyui install \
      --version "${COMFYUI_VERSION}" --nvidia --skip-torch-or-directml \
    && python -c "import cm_cli"

COPY requirements.txt /
RUN uv pip install -r /requirements.txt

COPY src/extra_model_paths.yaml /comfyui/

# Start ComfyUI once, on the CPU, so that a dependency that breaks its startup
# fails the build instead of surfacing as "server not reachable" on a worker.
RUN cd /comfyui && timeout 300 python main.py --quick-test-for-ci --cpu

COPY src/start.sh src/network_volume.py handler.py test_input.json /
RUN chmod +x /start.sh

CMD ["/start.sh"]
