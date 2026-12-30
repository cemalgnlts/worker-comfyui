"""Starts ComfyUI. Everything here is about making that start faster."""

import atexit
import gc
import os
import runpy
import sys

# Only a part of a larger file is needed, and reading all of it would delay
# ComfyUI on a slow disk
MAX_STARTUP_FILE_SIZE = 64 * 1024 * 1024


def write_startup_files(path):
    """List the files this start has read. start.sh reads them ahead."""
    files = set()
    for module in list(sys.modules.values()):
        files.add(getattr(getattr(module, "__spec__", None), "cached", None))
    with open("/proc/self/maps") as maps:
        files.update(line[line.index("/") :].strip() for line in maps if "/" in line)
    with open(path, "w") as f:
        for file in sorted(filter(None, files)):
            if os.path.isfile(file) and os.path.getsize(file) < MAX_STARTUP_FILE_SIZE:
                f.write(file + "\n")


if "WRITE_STARTUP_FILES" in os.environ:
    atexit.register(write_startup_files, os.environ["WRITE_STARTUP_FILES"])

# ComfyUI's thousands of imports trigger many collections that free nothing
gc.set_threshold(100_000, 20, 10)

sys.path[0] = "/comfyui"
runpy.run_path("/comfyui/main.py", run_name="__main__")
