# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reset the CUDA graph dispatch mode of a worker on drivers before r630.

On these drivers, once a process has launched kernels on five or more
non-default streams, every CUDA graph in that process replays with a larger
gap between nodes (about 180 ns more per node), for the life of the process
(see pytorch/pytorch#161104). A second CUDA context that runs one kernel on the
same GPU puts the process back in the fast mode, for existing and future
graphs. The worker does that once, from a short child process, after warmup.
"""

import ctypes
import os
import subprocess
import sys
import time

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# cuDriverGetVersion() of the first driver branch (r630) that has the fix.
FIXED_DRIVER_VERSION = 13060
RESET_TIMEOUT_S = 120
_CHILD_CODE = (
    "import torch; torch.cuda.set_device({index}); "
    "z = torch.zeros(1024, device='cuda'); z.add_(1.0); torch.cuda.synchronize()"
)


def cuda_driver_version() -> int | None:
    try:
        version = ctypes.c_int(0)
        if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)):
            return None
        return version.value
    except (OSError, AttributeError):
        return None


def reset_cuda_graph_dispatch(device_index: int) -> None:
    """Run one short child process with its own CUDA context on this GPU.

    No-op on non-CUDA platforms and on drivers that have the fix. Never raises.
    """
    if not current_platform.is_cuda():
        return
    version = cuda_driver_version()
    if version is None or version >= FIXED_DRIVER_VERSION:
        return
    start = time.perf_counter()
    try:
        subprocess.run(
            [sys.executable, "-c", _CHILD_CODE.format(index=device_index)],
            env=os.environ.copy(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=RESET_TIMEOUT_S,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as e:
        stderr = getattr(e, "stderr", None) or b""
        logger.warning(
            "CUDA graph dispatch reset on device %d failed (driver %d): %s %s",
            device_index,
            version,
            e,
            stderr[-300:].decode(errors="replace"),
        )
        return
    logger.info(
        "CUDA driver %d: reset CUDA graph dispatch on device %d in %.2f s",
        version,
        device_index,
        time.perf_counter() - start,
    )
