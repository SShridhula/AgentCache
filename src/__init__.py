import os
import sys

if sys.platform == "darwin":
    # torch and faiss-cpu each bundle libomp.dylib on macOS
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    # torch must load before faiss, or CLIP crashes with a segmentation fault
    import torch  # noqa: F401
