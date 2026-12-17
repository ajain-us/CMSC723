"""langwm: Language as Conditioning for World Models (CMSC 723 project)."""
import os as _os

# transformers 5 swaps in downloaded "hub kernels" (e.g. Liger) by default; they need
# Triton, which is not available on Windows. Use the standard PyTorch layers instead.
_os.environ.setdefault("USE_HUB_KERNELS", "0")

__version__ = "0.1.0"
