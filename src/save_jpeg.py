"""
ComfyUI node that saves images as JPEG, which no built-in node does.
"""

import os

import folder_paths
from PIL import Image


class SaveImageJPEG:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "ComfyUI"}),
                "quality": ("INT", {"default": 92, "min": 1, "max": 100}),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "image"

    def save_images(self, images, filename_prefix="ComfyUI", quality=92):
        height, width = images[0].shape[:2]
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), width, height
        )
        results = []
        for number, image in enumerate(images, counter):
            pixels = image.mul(255).clamp_(0, 255).byte().cpu().numpy()
            file = f"{name}_{number:05}_.jpg"
            # Without subsampling, because the default quarters the color
            # resolution, which blurs the edges of colored text
            Image.fromarray(pixels).convert("RGB").save(
                os.path.join(folder, file), quality=quality, subsampling=0
            )
            results.append({"filename": file, "subfolder": subfolder, "type": "output"})
        return {"ui": {"images": results}}


NODE_CLASS_MAPPINGS = {"SaveImageJPEG": SaveImageJPEG}
NODE_DISPLAY_NAME_MAPPINGS = {"SaveImageJPEG": "Save Image (JPEG)"}
