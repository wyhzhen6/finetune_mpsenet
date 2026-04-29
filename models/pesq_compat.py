import numpy as np


def _numpy_major_version():
    version = str(getattr(np, "__version__", "0")).split(".", 1)[0]
    try:
        return int(version)
    except ValueError:
        return 0


if _numpy_major_version() >= 2:
    raise ImportError(
        f"PESQ is required, but NumPy {np.__version__} is loaded from {np.__file__}. "
        "The installed pesq extension in this environment is built for NumPy 1.x. "
        "Fix the environment so seagcnet loads numpy<2 before running MP-SENet."
    )

try:
    from pesq import pesq
except Exception as exc:
    raise ImportError(
        "PESQ is required by MP-SENet, but importing pesq failed. "
        "Fix the seagcnet environment before training."
    ) from exc

PESQ_AVAILABLE = True
PESQ_IMPORT_ERROR = None
