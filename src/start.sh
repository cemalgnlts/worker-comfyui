#!/usr/bin/env bash

# Everything before "Starting ComfyUI" delays every cold start.

# ComfyUI's start reads thousands of small files one after another. Reading them
# in parallel first saves about a second if they are not in memory yet.
xargs -d '\n' -P 8 -n 64 cat < /startup_files.txt > /dev/null 2>&1 &

# Start SSH server if PUBLIC_KEY is set (enables remote access)
start_ssh() {
    mkdir -p ~/.ssh
    echo "$PUBLIC_KEY" > ~/.ssh/authorized_keys
    chmod 700 ~/.ssh
    chmod 600 ~/.ssh/authorized_keys

    # Generate host keys if they don't exist (removed during image build for security)
    for key_type in rsa ecdsa ed25519; do
        key_file="/etc/ssh/ssh_host_${key_type}_key"
        if [ ! -f "$key_file" ]; then
            ssh-keygen -t "$key_type" -f "$key_file" -q -N ''
        fi
    done

    service ssh start && echo "worker-comfyui: SSH server started" || echo "worker-comfyui: SSH server could not be started" >&2
}
if [ -n "$PUBLIC_KEY" ]; then
    start_ssh &
fi

# Allow operators to tweak verbosity. DEBUG also makes ComfyUI analyze its GPU
# memory after every node.
: "${COMFY_LOG_LEVEL:=INFO}"

comfy_args=(--disable-auto-launch --disable-metadata --verbose "$COMFY_LOG_LEVEL" --log-stdout)
handler_args=()

# Serve the API and don't shutdown the container
if [ "$SERVE_API_LOCALLY" == "true" ]; then
    comfy_args+=(--listen)
    handler_args+=(--rp_serve_api --rp_api_host=0.0.0.0)
fi

# Importing the partner nodes (paid API nodes) takes about a second
if [ -z "$COMFY_ORG_API_KEY" ]; then
    comfy_args+=(--disable-partner-nodes)
fi

# Runpod "cached model": the Hugging Face repository that is set on the endpoint.
# Its folders have the same names as on a network volume, without "models/".
cached_model="$(ls -dt /runpod-volume/huggingface-cache/hub/models--*/snapshots/*/ 2>/dev/null | head -n 1)"
if [ -n "$cached_model" ]; then
    if [ -d "${cached_model}split_files" ]; then
        cached_model="${cached_model}split_files/"
    fi
    sed "s#models/##; s#base_path:.*#base_path: ${cached_model}#" \
        /comfyui/extra_model_paths.yaml > /tmp/cached_model_paths.yaml
    comfy_args+=(--extra-model-paths-config /tmp/cached_model_paths.yaml)

    # A model that fits into the GPU's memory stays there, so ComfyUI does not
    # have to keep a copy in RAM. Making it takes about 0.2 seconds per GB.
    model_mb="$(du -sLm "$cached_model" | cut -f1)"
    gpu_mb="$(timeout 5 nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)"
    if [ "$model_mb" -lt $((gpu_mb * 9 / 10)) ]; then
        comfy_args+=(--fast-disk)
    fi
fi

# Extra ComfyUI flags, separated by spaces
read -ra extra_args <<< "$COMFY_ARGS"
comfy_args+=("${extra_args[@]}")

echo "worker-comfyui: Starting ComfyUI"
python -u /comfyui_main.py "${comfy_args[@]}" &

# PID file used by the handler to detect if ComfyUI is still running
echo $! > /tmp/comfyui.pid

echo "worker-comfyui: Starting handler"
python -u /handler.py "${handler_args[@]}"
