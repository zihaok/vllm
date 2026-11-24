# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The next decode step's input prep beside the DFlash-family (DSpark) drafter graph.

After a FULL-graph decode step the runner samples, runs the drafter graph, and only
then prepares the next step's inputs: the staged block-table writes, three small H2D
copies, the prep Triton chain, the attention-metadata CUDA graph and the lookback
gather. Of all of it only the token combine reads the drafts, yet the target graph
cannot start before the whole chain has run after the drafter graph.

Here the drafter graph forks the next step: on an eligible step the runner issues
that prep on a side stream that waits only for the fork event (recorded right before
the drafter graph launch), so the prep runs while the drafter graph runs. The main
stream waits for the prep before the token combine, then launches the target graph.

The drafter graph and the prep share two buffers: the gathered block tables and the
slot mappings (the drafter reads them, the prep rewrites them). The drafter therefore
gets its own copies (``make_drafter_block_tables``), refreshed every step after the
target's attention-metadata build, so it reads exactly the bytes it read before. On
an overlapped step the copy runs on the side stream after the previous drafter graph
has ended, and the next drafter waits for it. The attention-metadata graphs are
captured in a private pool (``metadata_graph_pool``), so their temporaries cannot
alias the drafter graph's while both run.

A step is eligible when the previous step forked (a FULL drafter graph ran) and it is
a pure decode step replayed as a FULL graph with a recorded metadata build in the
plain TP configuration (``GPUModelRunner._prep_overlap_static_ok``); every other step
runs the existing order.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import torch

_metadata_pool: Any = None


def metadata_graph_pool() -> Any:
    """The private graph pool of the attention-metadata CUDA graphs: their replays
    run beside the drafter graph, whose temporaries live in the global pool."""
    global _metadata_pool
    if _metadata_pool is None:
        _metadata_pool = torch.cuda.graph_pool_handle()
    return _metadata_pool


class PrepOverlap:
    """Events and the side stream of the runner's prep overlap (one per runner)."""

    def __init__(self, runner: Any):
        self.main: torch.cuda.Stream = runner.main_stream
        self.side = torch.cuda.Stream(runner.device)
        self.fork_ev = torch.cuda.Event()
        self.dend_ev = torch.cuda.Event()
        self.prep_ev = torch.cuda.Event()
        self.priv_ev = torch.cuda.Event()
        self.fork_fresh = False
        self.priv_pending = False
        self._on_side = False
        self.overlap_now = False
        self._shared_tables: list[torch.Tensor] = []
        self._private_tables: list[torch.Tensor] = []

    # --- setup ---------------------------------------------------------------------
    def make_drafter_block_tables(self, block_tables: Any) -> Any:
        """A shallow copy of the runner's BlockTables whose gathered tables and slot
        mappings are the drafter's own. It shares the persistent tables, block counts
        and layout with the runner's; the drafter never writes those."""
        p = copy.copy(block_tables)
        p.input_block_tables = [
            torch.zeros_like(t) for t in block_tables.input_block_tables
        ]
        p.slot_mappings = torch.zeros_like(block_tables.slot_mappings)
        p.input_block_table_ptrs = p._make_ptr_tensor(p.input_block_tables)
        p._num_dirty_rows = 0
        self._shared_tables = list(block_tables.input_block_tables)
        self._private_tables = list(p.input_block_tables)
        return p

    # --- per step ------------------------------------------------------------------
    def begin_step(self) -> bool:
        """At the top of execute_model: leave a side stream an aborted step left
        current, take the fork flag."""
        if self._on_side:
            torch.cuda.set_stream(self.main)
            self._on_side = False
        fresh, self.fork_fresh = self.fork_fresh, False
        self.overlap_now = False
        return fresh

    def eligible(self, fresh: bool, ok_static: bool) -> bool:
        self.overlap_now = fresh and ok_static
        return self.overlap_now

    def enter_side(self) -> None:
        """Point A: the step's prep goes to the side stream, after the previous
        drafter's fork."""
        self.side.wait_event(self.fork_ev)
        torch.cuda.set_stream(self.side)
        self._on_side = True

    def leave_side(self, input_batch: Any) -> None:
        """Point B: publish the prep, then (still on the side stream, after the
        previous drafter graph) refresh the drafter's tables; return to the main
        stream, which waits for the prep."""
        self.prep_ev.record(self.side)
        self.side.wait_event(self.dend_ev)
        self._copy_private()
        self.priv_ev.record(self.side)
        self.priv_pending = True
        torch.cuda.set_stream(self.main)
        self._on_side = False
        self.main.wait_event(self.prep_ev)
        # The batch's tensors were allocated on the side stream; the main stream
        # reads them from here on.
        for f in dataclasses.fields(input_batch):
            v = getattr(input_batch, f.name)
            if isinstance(v, torch.Tensor) and v.is_cuda:
                v.record_stream(self.main)

    def copy_private_serial(self) -> None:
        """A serial step (main stream) still refreshes the drafter's tables, after
        the metadata build."""
        self._copy_private()
        self.priv_pending = False

    def _copy_private(self) -> None:
        if self._private_tables:
            torch._foreach_copy_(self._private_tables, self._shared_tables)

    def before_propose(self) -> None:
        if self.priv_pending:
            self.main.wait_event(self.priv_ev)
            self.priv_pending = False

    # drafter hooks (DFlashSpeculator.propose, FULL graph only)
    def drafter_graph_begin(self, dummy_run: bool) -> None:
        if not dummy_run:
            self.fork_ev.record(self.main)
            self.fork_fresh = True

    def drafter_graph_end(self, dummy_run: bool) -> None:
        if not dummy_run:
            self.dend_ev.record(self.main)


def _drafter_is_dflash(runner: Any) -> bool:
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

        return isinstance(runner.speculator, DFlashSpeculator)
    except Exception:  # noqa: BLE001
        return False


def attach(runner: Any) -> PrepOverlap | None:
    """The runner's prep overlap when its drafter is DFlash-family, else None (the
    existing order runs)."""
    if not _drafter_is_dflash(runner):
        return None
    ov = getattr(runner, "prep_overlap", None)
    if ov is None:
        ov = PrepOverlap(runner)
    runner.speculator._prep_overlap = ov
    return ov
