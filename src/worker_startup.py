"""
Loaded by ComfyUI as a custom node, after all built-in nodes. Adds no nodes.
"""

import gc
import sys

import comfy.model_management
import nodes
import torch

NODE_CLASS_MAPPINGS = {}

device = comfy.model_management.get_torch_device()
if device.type == "cuda":
    try:
        # Driver-level calls succeed even when this PyTorch build has no kernels
        # for the GPU architecture, so launch one before the first job does.
        (torch.zeros(8, device=device) + 1).sum().item()
    except Exception as e:
        sys.exit(f"worker-comfyui: GPU is incompatible with this PyTorch build: {e}")

# PNG level 2 encodes in about 60 % of the time of ComfyUI's level 4 (0.3 s less
# for 2048x2048) and the files are only a few percent larger.
save_image_init = nodes.SaveImage.__init__


def fast_png_init(self):
    save_image_init(self)
    self.compress_level = 2


nodes.SaveImage.__init__ = fast_png_init

# ComfyUI collects garbage right after a job, while the handler is fetching the
# result, and that blocks its HTTP server. Frozen objects are not scanned.
gc.collect()
gc.freeze()
