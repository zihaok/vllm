# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the CUDA graph dispatch reset (v1/worker/cuda_graph_dispatch.py)."""

import inspect
import logging
import subprocess
import sys
import types
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.config.compilation import CompilationMode
from vllm.v1.worker import cuda_graph_dispatch as cgd
from vllm.v1.worker import gpu_worker

CHILD = (
    "import torch; torch.cuda.set_device({}); "
    "z = torch.zeros(1024, device='cuda'); z.add_(1.0); torch.cuda.synchronize()"
)


class _Recorder:
    def __init__(self, exc=None):
        self.calls = []
        self.exc = exc

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.exc is not None:
            raise self.exc


def _arm(monkeypatch, mod, *, cuda=True, driver=13050, exc=None):
    run = _Recorder(exc)
    monkeypatch.setattr(mod, "current_platform", SimpleNamespace(is_cuda=lambda: cuda))
    monkeypatch.setattr(mod, "cuda_driver_version", lambda: driver)
    monkeypatch.setattr(mod.subprocess, "run", run)
    return run


def _guard_outcomes(monkeypatch, mod):
    """Which (platform, driver) cases launch the child under this module's guard."""
    out = {}
    for cuda, driver in (
        (True, None),
        (True, 12080),
        (True, 13050),
        (True, 13059),
        (True, 13060),
        (True, 13080),
        (False, 13050),
    ):
        run = _arm(monkeypatch, mod, cuda=cuda, driver=driver)
        mod.reset_cuda_graph_dispatch(0)
        out[(cuda, driver)] = len(run.calls)
    return out


EXPECTED = {
    (True, None): 0,
    (True, 12080): 1,
    (True, 13050): 1,
    (True, 13059): 1,
    (True, 13060): 0,
    (True, 13080): 0,
    (False, 13050): 0,
}


def test_guard_runs_the_child_only_before_the_fixed_driver(monkeypatch):
    assert cgd.FIXED_DRIVER_VERSION == 13060
    assert _guard_outcomes(monkeypatch, cgd) == EXPECTED


def test_non_cuda_platform_never_reads_the_driver(monkeypatch):
    def boom():
        raise AssertionError("driver queried on a non-CUDA platform")

    run = _arm(monkeypatch, cgd, cuda=False)
    monkeypatch.setattr(cgd, "cuda_driver_version", boom)
    cgd.reset_cuda_graph_dispatch(0)
    assert run.calls == []


def test_child_command_env_and_timeout(monkeypatch, caplog):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    run = _arm(monkeypatch, cgd, driver=13050)
    with caplog.at_level(logging.INFO, logger=cgd.logger.name):
        cgd.reset_cuda_graph_dispatch(2)
    assert len(run.calls) == 1
    (cmd,), kwargs = run.calls[0]
    assert cmd == [sys.executable, "-c", CHILD.format(2)]
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
    assert kwargs["timeout"] == cgd.RESET_TIMEOUT_S
    assert kwargs["check"] is True
    assert kwargs["stdin"] is subprocess.DEVNULL
    info = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(info) == 1
    assert "13050" in info[0].getMessage() and "device 2" in info[0].getMessage()


@pytest.mark.parametrize(
    "exc",
    [
        subprocess.CalledProcessError(1, ["python"], stderr=b"CUDA out of memory"),
        subprocess.TimeoutExpired(["python"], 120),
        OSError("exec failed"),
    ],
)
def test_child_failure_logs_one_warning_and_never_raises(monkeypatch, caplog, exc):
    run = _arm(monkeypatch, cgd, driver=13050, exc=exc)
    with caplog.at_level(logging.INFO, logger=cgd.logger.name):
        cgd.reset_cuda_graph_dispatch(1)
    assert len(run.calls) == 1
    levels = [r.levelno for r in caplog.records]
    assert levels.count(logging.WARNING) == 1
    assert logging.INFO not in levels


def test_driver_version_absent_library(monkeypatch):
    def no_lib(name):
        raise OSError(name)

    monkeypatch.setattr(cgd.ctypes, "CDLL", no_lib)
    assert cgd.cuda_driver_version() is None


def _warmup_worker(events, enforce_eager):
    worker = object.__new__(gpu_worker.Worker)
    worker.cache_config = SimpleNamespace(
        enable_extensible_kv_cache=False, kv_cache_memory_bytes=0
    )
    compilation = SimpleNamespace(
        mode=CompilationMode.NONE,
        backend="",
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker.vllm_config = SimpleNamespace(
        compilation_config=compilation,
        kernel_config=SimpleNamespace(enable_jit_warmup=False),
    )
    worker.compilation_config = compilation
    worker.model_config = SimpleNamespace(enforce_eager=enforce_eager, seed=0)
    worker.parallel_config = SimpleNamespace(data_parallel_index=0)
    worker.use_v2_model_runner = False
    worker.device = SimpleNamespace(index=3)
    runner = MagicMock()
    runner.capture_model.side_effect = lambda: events.append("capture") or 0
    worker.model_runner = runner
    worker._get_cudagraph_capture_context = nullcontext
    return worker


@pytest.mark.parametrize("enforce_eager", [False, True])
def test_reset_runs_once_per_worker_after_capture(monkeypatch, enforce_eager):
    events = []
    for name in (
        "kernel_warmup",
        "set_random_seed",
        "freeze_gc_heap",
        "maybe_attach_gc_debug_callback",
        "enable_gpu_sync_check",
    ):
        monkeypatch.setattr(gpu_worker, name, lambda *a, **k: None)
    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False)
    )
    monkeypatch.setattr(
        gpu_worker,
        "reset_cuda_graph_dispatch",
        lambda index: events.append(("reset", index)),
    )
    gpu_worker.Worker._compile_or_warm_up_model(_warmup_worker(events, enforce_eager))
    assert events == ([] if enforce_eager else ["capture", ("reset", 3)])


# Seeded mutants of the guard: each must change the guard's outcome table,
# so the guard test above kills it.
MUTANTS = [
    ("version >= FIXED_DRIVER_VERSION", "version > FIXED_DRIVER_VERSION"),
    ("FIXED_DRIVER_VERSION = 13060", "FIXED_DRIVER_VERSION = 13050"),
    (
        "if version is None or version >= FIXED_DRIVER_VERSION:",
        "if version is not None and version >= FIXED_DRIVER_VERSION:",
    ),
    ("if not current_platform.is_cuda():", "if current_platform.is_cuda() is None:"),
    ("if version is None or version >= FIXED_DRIVER_VERSION:", "if version is None:"),
]


@pytest.mark.parametrize("old,new", MUTANTS)
def test_seeded_guard_mutants_are_killed(monkeypatch, old, new):
    src = inspect.getsource(cgd)
    assert src.count(old) == 1, old
    mutant = types.ModuleType("cuda_graph_dispatch_mutant")
    exec(
        compile(src.replace(old, new), "cuda_graph_dispatch_mutant", "exec"),
        mutant.__dict__,
    )
    assert _guard_outcomes(monkeypatch, mutant) != EXPECTED
