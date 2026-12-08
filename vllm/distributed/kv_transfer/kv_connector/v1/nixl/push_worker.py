# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated ``nixl-push-writer`` thread owns all push-related NIXL ops:
calls ``get_new_notifs`` (routing PUSH_REG internally; HB / completion
notifs are forwarded to the engine main thread), sends PUSH_REG via
``send_notif``, matches D registrations with P finished blocks, and
issues WRITE transfers via ``make_prepped_xfer`` / ``transfer``.

The engine main thread feeds the writer through queues:
``_reg_send_inbox`` (D-side regs to send), ``_finished_blocks_inbox``
(P-side blocks from metadata) and ``_pending_completion_notifs``
(non-PUSH_REG notifs forwarded back for HB / completion accounting).
The handshake-completion callback feeds ``_deferred_push_inbox`` with
matched pushes whose P→D handshake has finished so the writer can
(re-)issue the WRITE without ever blocking on the network.

When to push (P side): a request's pages are final once the GPU work of
the last step that scheduled it is complete. The P scheduler numbers its
steps; the main thread records a CUDA event on the current stream when it
binds a step's metadata (``record_step_fence``, before that step's
forward), and every push waits for the event of the first step after the
request's last step. A PUSH_REG built from P's response carries P's block
list and that step number, so the writer pushes on the registration; the
same blocks then arrive in the metadata (``push_finished_blocks``) one or
two steps later and are dropped. Registrations without them, and
requests whose metadata entry arrives first, take the metadata path.

Wake model: the writer self-polls every ``push_writer_poll_interval_ms``
(connector extra config, default ``_PUSH_WRITER_POLL_INTERVAL_MS``) while
it has timed work: unmatched ``_push_finished_blocks`` (P-side blocks
waiting for a D PUSH_REG notif that has no other wake source), pushes
waiting for their fence, WRITEs not yet seen complete (each probe lets
NIXL send the completion notif to D as soon as the WRITE is done, instead
of at the main thread's next poll), and, once a PUSH_REG with P's block
list has been seen, live requests not pushed yet (their PUSH_REG can
arrive at any time). All other progress is
event-driven: the engine main thread sets ``_push_writer_wake`` from
``start_load_kv`` (when handing it new work) and from ``get_finished``
(so each engine step gives the writer a chance to drain NIXL notifs);
the handshake-completion callback sets the same event after a deferred
PUSH_REG send or a deferred push WRITE has been queued. When a request's
lease expires (the base worker reports it via ``done_sending``) or the WRITE completes,
``get_finished`` enqueues an eviction onto ``_evict_finished_inbox`` so
the writer drops any leftover ``_push_finished_blocks`` /
``_pending_d_registrations`` / fenced pushes and stops self-polling.
"""

import queue
import threading
import time
from collections import defaultdict, deque
from collections.abc import Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, NamedTuple

import msgspec
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    RemoteMeta,
    ReqId,
    ReqMeta,
    TransferHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_attention_spec,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import get_base_request_id
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Writer-thread poll cadence while there is in-flight push state. When
# fully idle, the writer blocks on a wake event signalled by the engine
# main thread (start_load_kv / get_finished). Smaller -> lower latency
# while active, slightly more CPU.
_PUSH_WRITER_POLL_INTERVAL_MS = 1.0

# Step fences kept per P worker. A push needs the fence of the first step
# after the request's last step; once that one is dropped, any later fence
# also orders the push (it only waits longer).
_MAX_STEP_FENCES = 64

# Census of the push paths, logged at INFO at the first push and then at most
# once per interval while it changes.
_PUSH_COUNT_KEYS = (
    "registration",
    "metadata",
    "metadata_duplicate",
    "dropped_before_fence",
    "list_mismatch",
)
_PUSH_COUNTS_LOG_INTERVAL_S = 30.0


def _is_block_ids(ids: Any) -> bool:
    """A non-empty block list as P returns it: per-group lists of ints (or one
    flat list)."""
    if not isinstance(ids, (list, tuple)) or not ids:
        return False
    groups = ids if isinstance(ids[0], (list, tuple)) else [ids]
    return all(
        isinstance(g, (list, tuple)) and all(type(b) is int for b in g) for g in groups
    )


class _FencedPush(NamedTuple):
    """A push whose blocks and D registration are known, waiting for the
    fence of the first step after ``last_step`` (None: no fence)."""

    blocks: BlockIds
    registration: dict[str, Any]
    last_step: int | None
    # Pushed on the registration, before the metadata entry.
    early: bool


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    # Distinguishes push from pull in the NIXL compatibility hash.
    _TRANSFER_MODE: str = "push"

    _supports_pp_hma = True

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes to a PP-sharded producer must be notif-only,
        # like the PUSH_REG path.
        self._hb_handshake_notif_only = True

        # Push-specific state.
        # P-side: outgoing WRITE handles awaiting completion, keyed by
        # request_id. Mutated by writer (submit) and main thread
        # (``_pop_done_transfers``); guarded by
        # ``_sending_transfers_lock``.
        self._sending_transfers = defaultdict[ReqId, list[TransferHandle]](list)
        self._send_failures: set[ReqId] = set()
        self._sending_transfers_lock = threading.Lock()

        # Writer-thread owned matching state.
        # P-side: finished request blocks received from scheduler metadata
        # that have not yet been matched with an incoming D registration.
        self._push_finished_blocks: dict[ReqId, BlockIds] = {}
        # P-side: D registrations received via NIXL notification that have
        # not yet been matched with a finished P request.
        self._pending_d_registrations: dict[ReqId, dict[str, Any]] = {}

        # Cross-thread channels.
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._finished_blocks_inbox: queue.Queue[tuple[str, BlockIds]] = queue.Queue()
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        # Main thread → writer: req_ids whose lease has expired or whose
        # WRITE has completed. Writer drops them from
        # ``_push_finished_blocks`` so an unmatched entry doesn't keep the
        # writer busy-polling forever.
        self._evict_finished_inbox: queue.Queue[str] = queue.Queue()
        # Handshakes that have just completed and are ready for the WRITE on wthread
        self._deferred_push_inbox = queue.Queue[tuple[str, BlockIds, dict[str, Any]]]()

        # Wake signal from engine main thread (start_load_kv / get_finished).
        # Writer self-polls at _PUSH_WRITER_POLL_INTERVAL_MS while it has
        # active in-flight state; otherwise it blocks until signalled.
        self._push_writer_wake = threading.Event()

        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

        # P-side push fences: (step number, CUDA event recorded when the step's
        # metadata was bound). Appended by the main thread, read by the writer.
        self._push_fences = current_platform.is_cuda_alike()
        self._step_fences: deque[tuple[int, torch.cuda.Event]] = deque()
        self._step_fences_lock = threading.Lock()
        # Push on the PUSH_REG (P's block list from D) when fences order it;
        # the host-buffer path keeps pushing on the metadata entry.
        self._push_on_registration = self._push_fences and not self.use_host_buffer
        # Writer-thread owned: pushes waiting for their fence, by P request id.
        self._fenced_pushes: dict[ReqId, _FencedPush] = {}
        # Writer-thread owned: requests pushed on their registration, kept
        # until their metadata entry arrives (dropped as a duplicate) or the
        # lease has long passed.
        self._registration_pushes: dict[ReqId, tuple[BlockIds, float]] = {}
        self._registration_push_ttl = 2.0 * float(
            self.kv_transfer_config.get_from_extra_config("kv_lease_duration", 30)
        )
        self._last_registration_push_prune = 0.0
        # Writer-thread owned: the last step of each ``_push_finished_blocks``
        # entry.
        self._push_finished_last_steps: dict[ReqId, int | None] = {}
        # Writer-thread owned: (request, WRITE handle) pairs seen finished by
        # the writer's probe (a released handle id can be reused), and whether
        # any outstanding WRITE was not.
        self._probed_handles: set[tuple[ReqId, TransferHandle]] = set()
        self._unprobed_writes = False
        # Writer-thread owned: P requests whose push has started (one push per
        # request on this worker; later registrations for it are parked),
        # kept until the request is done or expired.
        self._pushed: set[ReqId] = set()
        # Writer-thread owned: a PUSH_REG with P's block list has been seen
        # (the decoder side can use the registration path).
        self._seen_registration_fields = False
        # Writer-thread owned: requests whose notif / push already logged an
        # error (logged once per request).
        self._logged_errors: set[str] = set()
        self._push_writer_poll_s = (
            float(
                self.kv_transfer_config.get_from_extra_config(
                    "push_writer_poll_interval_ms", _PUSH_WRITER_POLL_INTERVAL_MS
                )
            )
            / 1000.0
        )
        # Writer-thread owned: census of the push paths (cumulative).
        self._push_counts = dict.fromkeys(_PUSH_COUNT_KEYS, 0)
        self._push_counts_logged: dict[str, int] | None = None
        self._push_counts_log_at = 0.0

    # --- Lifecycle ----------------------------------------------------- #

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]):
        super().register_kv_caches(kv_caches)
        if self._mixed_mem_types:
            raise NotImplementedError(
                "NixlPushConnector does not support mixed-memory KV caches"
            )
        if self._push_writer_thread is None:
            self._push_writer_thread = threading.Thread(
                target=self._push_writer_loop,
                daemon=True,
                name="nixl-push-writer",
            )
            self._push_writer_thread.start()
            logger.info("nixl-push-writer thread started (rank=%d)", self.tp_rank)

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
        local_region_ids: Sequence[int] | None = None,
    ) -> None:
        super()._validate_remote_agent_handshake(
            nixl_agent_meta, remote_tp_size, remote_dcp_size, local_region_ids
        )
        assert self.transfer_topo is not None
        if (
            self._head_sharded_draft_regions
            and self.transfer_topo.tp_size != remote_tp_size
        ):
            raise NotImplementedError(
                "NIXL push mode does not support a head-sharded draft's KV "
                "under an MLA target with heterogeneous TP. Use pull mode."
            )

    def shutdown(self) -> None:
        self._push_writer_stop.set()
        # Unblock the writer if it's waiting in the no-active-state branch.
        self._push_writer_wake.set()
        if self._push_writer_thread is not None:
            self._push_writer_thread.join(timeout=2)
            self._push_writer_thread = None
        with self._sending_transfers_lock:
            for handles in self._sending_transfers.values():
                for handle in handles:
                    self.nixl_wrapper.release_xfer_handle(handle)
            self._sending_transfers.clear()
            self._send_failures.clear()
        super().shutdown()

    # --- Engine-main-thread entry point -------------------------------- #

    def record_step_fence(self, metadata: NixlConnectorMetadata) -> None:
        """Record the push fence of a numbered step (main thread).

        The model runner binds a step's metadata before the step's forward,
        so every earlier step's GPU work (forward, sampling and drafter) is
        enqueued on the current stream by now: the event completes after all
        of it.
        """
        seq = metadata.push_step_seq
        if not seq or not self._push_fences:
            return
        if torch.cuda.is_current_stream_capturing():
            return
        event = torch.cuda.Event()
        event.record()
        with self._step_fences_lock:
            self._step_fences.append((seq, event))
            if len(self._step_fences) > _MAX_STEP_FENCES:
                self._step_fences.popleft()

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer NIXL ops to the writer thread."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            return

        # D-side: track reqs waiting for P to push.
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, self._physical_blocks_per_logical_kv_block
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            # Update last activity from this remote (same as pull), but only for
            # an already-connected engine so we never leave an _engine_last_active
            # entry without a _remote_agents entry (breaks _cleanup_remote_engine).
            if remote_engine_id in self._remote_agents:
                self._engine_last_active[remote_engine_id] = time.perf_counter()

            logger.debug(
                "start_load_kv (push) for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            self._recving_metadata[req_id] = meta

        # --- D-side: registrations to send to P via NIXL ---
        if metadata.push_registrations:
            for req_id, reg_data in metadata.push_registrations.items():
                self._reg_send_inbox.put((req_id, reg_data))
            self._push_writer_wake.set()

        # --- P-side: newly finished blocks awaiting a D registration match ---
        if metadata.push_finished_blocks:
            # Without the request's last step, fence on this step: it is
            # scheduled after the request finished.
            this_step = metadata.push_step_seq - 1 if metadata.push_step_seq else None
            for req_id, block_ids in metadata.push_finished_blocks.items():
                last_step = metadata.push_finished_last_steps.get(req_id, this_step)
                self._finished_blocks_inbox.put((req_id, block_ids, last_step))
            self._push_writer_wake.set()

        # Batch + lease tracking (same as pull).
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            assert req_id not in self._reqs_to_send
        # Rebase scheduler-clock deadlines onto this worker's clock — see the
        # equivalent block in pull_worker.start_load_kv for the rationale.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Heartbeats still leave from the main thread (base worker behaviour).
        self._send_heartbeats(metadata)

    # --- Writer thread ------------------------------------------------- #

    def _push_writer_loop(self) -> None:
        self._set_writer_device()
        sleep_s = self._push_writer_poll_s

        while not self._push_writer_stop.is_set():
            try:
                # 1. D registrations to send.
                while True:
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._send_registration_to_p(rid, rd)

                # 2. Deferred P→D pushes whose handshake just completed; do xfer now
                while True:
                    try:
                        rid, blocks, rd = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._do_start_push_kv(rid, blocks, rd)

                # 3. P-side finished blocks; match against pending regs.
                while True:
                    try:
                        rid, blocks, last_step = (
                            self._finished_blocks_inbox.get_nowait()
                        )
                    except queue.Empty:
                        break
                    self._on_finished_blocks(rid, blocks, last_step)

                # 3b. Evict finished blocks for requests that have either
                # completed (WRITE acknowledged) or whose lease expired
                # without a D registration.  Drop pending registrations
                # for the same reason so we don't leak state.
                while True:
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    self._evict_push_state(rid)

                # 4. NIXL notifs: route PUSH_REG; forward the rest. One bad
                # PUSH_REG must not drop the rest of the batch.
                for notifs in self.nixl_wrapper.get_new_notifs().values():
                    for notif in notifs:
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            try:
                                self._handle_push_reg_notif(notif)
                            except Exception:
                                self._log_error_once(
                                    notif[:160], "PUSH_REG notif failed; skipped"
                                )
                        else:
                            self._pending_completion_notifs.put(notif)

                # 5. Pushes whose fence has completed.
                self._start_fenced_pushes()

                # 6. Completion probe of the outstanding WRITEs.
                self._probe_sending_transfers()

                # 7. Census of the push paths (low rate).
                self._log_push_counts()
            except Exception:
                logger.exception("nixl-push-writer error; continuing")

            # Self-poll only while there is timed work with no other wake
            # source (see module docstring); otherwise wait for the main
            # thread.
            if self._has_timed_work():
                self._push_writer_stop.wait(timeout=sleep_s)
            else:
                self._push_writer_wake.wait()
                self._push_writer_wake.clear()

    def _set_writer_device(self) -> None:
        """Bind the writer to this worker's device, as the handshake thread
        is: it queries CUDA events (push fences) and posts NIXL CUDA IPC
        transfers, and with every GPU visible a new thread starts on
        device 0."""
        if not self.use_host_buffer:
            current_platform.set_device(self.device_id)

    def _has_timed_work(self) -> bool:
        return bool(
            self._push_finished_blocks
            or self._fenced_pushes
            or self._unprobed_writes
            or (
                self._seen_registration_fields
                # set.issubset is one C call: atomic against the main thread.
                and not self._reqs_to_process.issubset(self._pushed)
            )
        )

    def _log_error_once(self, key: Any, msg: str) -> None:
        key = str(key)
        if key in self._logged_errors:
            return
        if len(self._logged_errors) >= 1024:
            self._logged_errors.clear()
        self._logged_errors.add(key)
        logger.exception("nixl-push-writer: %s (%s)", msg, key)

    def _evict_push_state(self, rid: str) -> None:
        """Drop the writer's state of a request that is done or expired."""
        self._pushed.discard(rid)
        self._push_finished_blocks.pop(rid, None)
        self._push_finished_last_steps.pop(rid, None)
        self._pending_d_registrations.pop(rid, None)
        # Parked duplicate registrations name P's request id.
        for d_rid in [
            d
            for d, reg in self._pending_d_registrations.items()
            if reg.get("remote_request_id") == rid
        ]:
            del self._pending_d_registrations[d_rid]
        # A push still waiting for its fence must not start.
        if self._fenced_pushes.pop(rid, None) is not None:
            self._push_counts["dropped_before_fence"] += 1

    def _handle_push_reg_notif(self, notif: bytes) -> None:
        try:
            reg_data = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        rid = reg_data.get("request_id") if isinstance(reg_data, dict) else None
        if not isinstance(rid, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return

        # A registration that names P's request finds its metadata entry by that
        # id; an older one by D's request id (exact, then the base id).
        p_rid = reg_data.get("remote_request_id")
        if isinstance(p_rid, str) and p_rid in self._push_finished_blocks:
            match = (p_rid, self._push_finished_blocks.pop(p_rid))
        else:
            match = self._pop_matching_finished_blocks(rid)
        if match is not None:
            fin_id, blocks = match
            last_step = self._push_finished_last_steps.pop(fin_id, None)
            self._push_when_fenced(fin_id, blocks, reg_data, last_step, early=False)
            return
        p_rid = self._registration_push_request(reg_data)
        if p_rid is not None:
            self._push_when_fenced(
                p_rid,
                self._as_grouped_block_ids(reg_data["remote_block_ids"]),
                reg_data,
                reg_data["remote_last_step"],
                early=True,
            )
            return
        self._pending_d_registrations[rid] = reg_data

    def _registration_push_request(self, reg_data: dict[str, Any]) -> str | None:
        """P's request id if the writer can push on this registration: it
        carries P's block list and last step, and the request is live here
        and not pushed or queued yet."""
        if not self._push_on_registration:
            return None
        p_rid = reg_data.get("remote_request_id")
        last_step = reg_data.get("remote_last_step")
        if (
            not isinstance(p_rid, str)
            or type(last_step) is not int
            or last_step <= 0
            or not _is_block_ids(reg_data.get("remote_block_ids"))
        ):
            return None
        self._seen_registration_fields = True
        if (
            p_rid not in self._reqs_to_process
            or p_rid in self._pushed
            or p_rid in self._fenced_pushes
            or p_rid in self._registration_pushes
        ):
            return None
        return p_rid

    def _on_finished_blocks(
        self, rid: str, blocks: BlockIds, last_step: int | None
    ) -> None:
        """A finished request's blocks from the step metadata (writer)."""
        self._prune_registration_pushes()
        pushed = self._registration_pushes.pop(rid, None)
        if pushed is not None:
            # Already pushed on the registration; the lists come from the same
            # ``request_finished`` and must be equal.
            self._push_counts["metadata_duplicate"] += 1
            self._check_same_blocks(rid, pushed[0], blocks)
            return
        pending = self._fenced_pushes.get(rid)
        if pending is not None and pending.early:
            # Still waiting for its fence: push the metadata's list.
            self._check_same_blocks(rid, pending.blocks, blocks)
            self._fenced_pushes[rid] = _FencedPush(
                blocks, pending.registration, last_step, early=False
            )
            return
        matched = self._pop_matching_registration(rid)
        if matched is not None:
            self._push_when_fenced(rid, blocks, matched, last_step, early=False)
        else:
            self._push_finished_blocks[rid] = blocks
            self._push_finished_last_steps[rid] = last_step

    def _check_same_blocks(self, rid: str, pushed: BlockIds, blocks: BlockIds) -> None:
        def canonical(ids: BlockIds) -> list[list[int]]:
            return [list(g) for g in self._as_grouped_block_ids(ids)]

        if canonical(pushed) != canonical(blocks):
            self._push_counts["list_mismatch"] += 1
            logger.error(
                "Push of request %s: the registration's block list differs from "
                "the step metadata's",
                rid,
            )

    def _prune_registration_pushes(self) -> None:
        now = time.perf_counter()
        if (
            not self._registration_pushes
            or now - self._last_registration_push_prune < 1.0
        ):
            return
        self._last_registration_push_prune = now
        cutoff = now - self._registration_push_ttl
        for rid in [r for r, (_, t) in self._registration_pushes.items() if t < cutoff]:
            del self._registration_pushes[rid]

    # --- Push fence (writer thread) ----------------------------------- #

    def _fence_done(self, last_step: int | None, early: bool) -> bool:
        """Whether the GPU work of every step up to ``last_step`` is complete
        on this worker: the fence of the first recorded step after it has
        completed.

        A metadata push without a last step, or on a worker that records no
        fences (no CUDA events, or a runner that never binds numbered
        metadata), keeps the old order: it starts at once. A push on the
        registration always waits for a fence.
        """
        if last_step is None or not self._push_fences:
            return not early
        with self._step_fences_lock:
            if not self._step_fences:
                return not early
            event = next((ev for seq, ev in self._step_fences if seq > last_step), None)
        return event is not None and event.query()

    def _push_when_fenced(
        self,
        p_rid: str,
        blocks: BlockIds,
        registration: dict[str, Any],
        last_step: int | None,
        early: bool,
    ) -> None:
        if self._fence_done(last_step, early):
            self._start_push(p_rid, blocks, registration, early)
        else:
            self._fenced_pushes[p_rid] = _FencedPush(
                blocks, registration, last_step, early
            )

    def _start_fenced_pushes(self) -> None:
        for p_rid, push in list(self._fenced_pushes.items()):
            try:
                if self._fence_done(push.last_step, push.early):
                    del self._fenced_pushes[p_rid]
                    self._start_push(p_rid, push.blocks, push.registration, push.early)
            except Exception:
                # Stays queued (retried; the lease eviction ends it).
                self._log_error_once(p_rid, "fenced push failed")

    def _start_push(
        self,
        p_rid: str,
        blocks: BlockIds,
        registration: dict[str, Any],
        early: bool,
    ) -> None:
        if early:
            # Its metadata entry is dropped when it arrives, pushed or not.
            self._registration_pushes[p_rid] = (blocks, time.perf_counter())
            if p_rid not in self._reqs_to_process:
                self._push_counts["dropped_before_fence"] += 1
                logger.warning(
                    "Not pushing request %s: released before its fence completed",
                    p_rid,
                )
                return
        self._push_counts["registration" if early else "metadata"] += 1
        self._pushed.add(p_rid)
        self._do_start_push_kv(p_rid, blocks, registration)

    def _log_push_counts(self) -> None:
        """Log the push-path census when it changed: at once the first time,
        then at most once per ``_PUSH_COUNTS_LOG_INTERVAL_S``."""
        counts = self._push_counts
        if not any(counts.values()) or counts == self._push_counts_logged:
            return
        now = time.perf_counter()
        if (
            self._push_counts_logged is not None
            and now - self._push_counts_log_at < _PUSH_COUNTS_LOG_INTERVAL_S
        ):
            return
        self._push_counts_logged = dict(counts)
        self._push_counts_log_at = now
        logger.info(
            "NixlPushConnector pushes: on registration %d, on step metadata %d, "
            "step-metadata duplicates dropped %d, dropped before the fence %d, "
            "block-list mismatches %d",
            *(counts[k] for k in _PUSH_COUNT_KEYS),
        )

    def _probe_sending_transfers(self) -> None:
        """Check every outstanding WRITE the writer has not seen finish.

        NIXL sends a WRITE's completion notif to D from the status check that
        first sees the WRITE done, so probing here (every poll) lets D see it
        without waiting for this worker's next engine step. NIXL keeps a
        finished handle's status, so the main thread's own check in
        ``get_transfer_results`` (release, accounting, failures) sees the
        same result. The lock keeps the two threads off the same handle.
        """
        if not self._sending_transfers:
            self._probed_handles.clear()
            self._unprobed_writes = False
            return
        unprobed = False
        with self._sending_transfers_lock:
            live: set[tuple[ReqId, TransferHandle]] = set()
            for req_id, handles in self._sending_transfers.items():
                for handle in handles:
                    key = (req_id, handle)
                    live.add(key)
                    if key in self._probed_handles:
                        continue
                    try:
                        state = self.nixl_wrapper.check_xfer_state(handle)
                    except Exception:
                        # Reported by the main thread's own check.
                        state = "ERR"
                    if state == "PROC":
                        unprobed = True
                    else:
                        self._probed_handles.add(key)
            self._probed_handles &= live
        self._unprobed_writes = unprobed

    # --- D-side registration send (writer thread) ---------------------- #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        """Handshake (if needed) then send PUSH_REG. ``send_notif`` always
        executes on the writer; the handshake runs on the background executor
        and the request is re-queued onto ``_reg_send_inbox`` once it
        completes (at which point ``_ensure_handshake`` returns ``None`` and we
        send directly)."""
        remote_pp_size = reg_data.get("remote_pp_size", 1)
        fut = self._ensure_handshake(
            reg_data["remote_engine_id"],
            reg_data["remote_host"],
            reg_data["remote_port"],
            reg_data["remote_tp_size"],
            pp_size=remote_pp_size,
            # D only ever sends PUSH_REG notifs to P and never reads or writes
            # P's memory in push mode, so it never needs the transfer
            # descriptors set up by the full add_remote_agent path.
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f: Future[tuple[dict[tuple[int, int], str], float]],
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
        ) -> None:
            try:
                f.result()
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_handshake_failed", req_id=rid, error=e
                )
                self._failed_recv_reqs.put(rid)
                return
            # Re-queue for the writer to send now that the handshake is done.
            self._reg_send_inbox.put((rid, rd))
            # Wake the writer so it sends the PUSH_REG promptly even if
            # otherwise parked.
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        notif_msg = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg_data)
        # _remote_agents is mutated on other threads; snapshot under the lock.
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            self._failed_recv_reqs.put(req_id)
            return
        for rank, agent_name in agents.items():
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=req_id,
                    error=e,
                    remote_rank=rank,
                )
                self.xfer_stats.record_failed_notification()
                # Earlier registrations may still trigger WRITEs into D's blocks.
                # Keep the receive pending until those writes are finished.
        logger.debug(
            "Sent PUSH_REG for %s to engine %s (%dB)", req_id, engine_id, len(notif_msg)
        )

    # --- Matching helpers --------------------------------------------- #

    def _pop_matching_registration(self, request_id: str) -> dict[str, Any] | None:
        """Pop the D-side registration matching *request_id*.

        Exact key first, then a registration that names this P request
        (``remote_request_id``), then a match after stripping the random
        suffix from both sides. No match leaves the request unmatched (push
        not started).
        """
        data = self._pending_d_registrations.pop(request_id, None)
        if data is not None:
            return data
        # A parked registration that names this P request.
        for reg_id, reg in self._pending_d_registrations.items():
            if reg.get("remote_request_id") == request_id:
                return self._pending_d_registrations.pop(reg_id)
        base_id = get_base_request_id(request_id)
        for reg_id in list(self._pending_d_registrations):
            if get_base_request_id(reg_id) == base_id:
                return self._pending_d_registrations.pop(reg_id)
        return None

    def _pop_matching_finished_blocks(
        self, request_id: str
    ) -> tuple[str, BlockIds] | None:
        """Pop the P-side finished blocks matching *request_id*.

        Same lookup as ``_pop_matching_registration``: exact key, then a
        match after stripping the random suffix from both sides.
        """
        blocks = self._push_finished_blocks.pop(request_id, None)
        if blocks is not None:
            return request_id, blocks
        base_id = get_base_request_id(request_id)
        for fin_id in list(self._push_finished_blocks):
            if get_base_request_id(fin_id) == base_id:
                return fin_id, self._push_finished_blocks.pop(fin_id)
        return None

    # --- WRITE transfer logic (writer thread) ------------------------- #

    def _do_start_push_kv(
        self,
        request_id: str,
        local_block_ids: BlockIds,
        registration_data: dict[str, Any],
    ) -> None:
        """Start push-based KV transfer from P worker to D node.

        The P→D handshake runs on the base worker's background executor.
        If it isn't ready yet we register a completion callback, defer the
        WRITE, and re-drive this request via ``_deferred_push_inbox`` once
        the handshake resolves -- so the writer thread never blocks on the
        network (mirrors ``_send_registration_to_p``).
        """
        if not local_block_ids:
            logger.warning("No local blocks to push for request %s", request_id)
            return

        # ``local_block_ids`` are P's logical block IDs; ``remote_block_ids``
        # (D's, from the PUSH_REG notif) are also logical.
        decode_engine_id = registration_data["decode_engine_id"]
        remote_block_ids = registration_data["local_block_ids"]
        decode_request_id = registration_data["request_id"]

        # Runs on the background executor; defer the WRITE until it's ready.
        fut = self._ensure_handshake(
            decode_engine_id,
            registration_data["decode_host"],
            registration_data["decode_port"],
            registration_data["decode_tp_size"],
        )
        if fut is not None:

            def _on_handshake(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                rid: str = request_id,
                blocks: BlockIds = local_block_ids,
                rd: dict[str, Any] = registration_data,
            ) -> None:
                if (e := f.exception()) is not None:
                    # The engine reclaims the blocks via the TTL so we dont free here
                    self._log_failure(
                        failure_type="push_handshake_failed", req_id=rid, error=e
                    )
                    return
                self._deferred_push_inbox.put((rid, blocks, rd))
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return
        # Keep the engine alive while it is actively receiving pushes, mirroring
        # how pull-mode transfers touch _engine_last_active in start_load_kv.
        self._engine_last_active[decode_engine_id] = time.perf_counter()

        logical_local = self._as_grouped_block_ids(local_block_ids)
        logical_remote = self._as_grouped_block_ids(remote_block_ids)
        physical_local = self._logical_to_kernel_block_ids(
            logical_local, self._physical_blocks_per_logical_kv_block
        )

        push_meta = ReqMeta(
            local_block_ids=logical_local,
            local_physical_block_ids=physical_local,
            tp_size=self.world_size,
            remote=RemoteMeta(
                block_ids=logical_remote,
                host="",
                port=0,
                engine_id=decode_engine_id,
                request_id=decode_request_id,
            ),
        )

        t0 = time.perf_counter()
        self._xfer_blocks_for_req(req_id=request_id, meta=push_meta)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if elapsed_ms > 200.0:
            logger.warning(
                "_do_start_push_kv for %s took %.1fms (slow NIXL submission)",
                request_id,
                elapsed_ms,
            )

    @staticmethod
    def _as_grouped_block_ids(block_ids: BlockIds) -> BlockIds:
        """Normalise a sequence of block IDs to a tuple-of-groups shape.

        ``BlockIds`` is canonically a tuple of per-group lists, but some
        registration payloads collapse a single-group case to a flat
        list. Re-wrap that case so downstream group-aware helpers see a
        consistent shape."""
        if block_ids and not isinstance(block_ids[0], (list, tuple)):
            return (list(block_ids),)
        return block_ids

    def _xfer_blocks_for_req(self, req_id: str, meta: ReqMeta):
        """Issue WRITE transfers to one or more remote TP ranks."""
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        # Expand D's logical IDs using the ratio learned during the
        # NIXL handshake. ``meta`` is freshly built by
        # ``_do_start_push_kv`` so mutating it here is safe.
        meta.remote.block_ids = self._logical_to_kernel_block_ids(
            meta.remote.block_ids,
            remote_info.remote_physical_blocks_per_logical,
        )
        remote_block_ids = meta.remote.block_ids
        local_block_ids = meta.local_physical_block_ids
        if not self._dst_pairs[engine_id].groups_match:
            raise NotImplementedError(
                "NixlPushConnector does not support different producer and "
                "consumer cache-group layouts"
            )

        # MLA latent is replicated across D's TP ranks: the tp-mapping
        # collapses it to one rank (fine for reads), but push must WRITE every
        # D rank or the rest decode stale KV. For hybrid MLA+SSM the sharded
        # SSM state already targets every covered D rank, so only the
        # attention groups need widening; pure MLA writes to all handshaked
        # ranks (only the dst differs per rank).
        replicate_attn = self.use_mla and tp_ratio < 0
        if replicate_attn and not self._has_mamba:
            assert len(plan.all_source_ranks) == 1
            write_ranks = sorted(self.dst_xfer_side_handles[engine_id])
        else:
            write_ranks = list(plan.all_source_ranks)

        num_groups = len(local_block_ids)

        def group_ids(block_ids: BlockIds, rank: int) -> BlockIds:
            return [
                list(block_ids[g])
                if (self._is_csa_linear and tp_ratio < 0)
                or (replicate_attn and _is_attention_spec(self._group_spec_types[g]))
                or rank in plan.source_ranks_per_group[g]
                else []
                for g in range(num_groups)
            ]

        read_specs = [
            ReadSpec(
                remote_rank=rank,
                local_block_ids=group_ids(local_block_ids, rank),
                remote_block_ids=group_ids(remote_block_ids, rank),
            )
            for rank in write_ranks
        ]

        handles: list[int] = []
        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _xfer_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            if tp_ratio < 0 and (not self.use_mla or len(plan.all_source_ranks) > 1):
                # Multiple targets: write each rank its chunk of local memory.
                # Hybrid MLA+SSM also lands here: its split handles replicate
                # the attention descriptors and chunk only the SSM state.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
            else:
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]

            remote_xfer_side_handle = self.dst_xfer_side_handles[meta.remote.engine_id][
                spec.remote_rank
            ]

            handle = self._xfer_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
            )
            if handle is not None:
                handles.append(handle)

        # Publish all the request's WRITE handles in one locked update: a
        # partial set would let ``_pop_done_transfers`` finish the request
        # early, then double-report it as the remaining writes land.
        if handles:
            with self._sending_transfers_lock:
                self._sending_transfers[req_id].extend(handles)

    def _xfer_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        remote_xfer_side_handle: int,
    ) -> int | None:
        """Post a WRITE point-to-point xfer request.

        Returns the in-flight transfer handle (so the caller can track all of
        a request's handles atomically), or ``None`` if nothing was submitted.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        if block_size_ratio > 1:
            local_block_ids, remote_block_ids = (
                self._map_block_ids_for_block_size_ratio(
                    local_block_ids, remote_block_ids, block_size_ratio
                )
            )

        notif_id = f"{remote_request_id}:{self.world_size}".encode()

        if len(local_block_ids) == 0:
            logger.warning("No blocks to push for request %s", request_id)
            return None

        # Prefix caching: D allocated only uncached blocks, so on a partial hit it
        # sends fewer than P's. End-trim P's blocks to that same suffix so we WRITE only
        # the uncomputed tail into D's slots. Runs on kernel ids, post-expansion.
        remote_block_ids, local_block_ids = self._apply_prefix_caching(
            decode_block_ids=remote_block_ids,
            prefill_block_ids=local_block_ids,
            decode_physical_per_logical=remote_info.remote_physical_blocks_per_logical,
            prefill_physical_per_logical=self._physical_blocks_per_logical_kv_block,
        )

        local_block_ids = list(local_block_ids)
        remote_block_ids = list(remote_block_ids)
        assert len(local_block_ids) == len(remote_block_ids), (
            f"push group-count mismatch for {request_id}: {len(local_block_ids)} "
            f"local vs {len(remote_block_ids)} remote groups"
        )
        for i in range(len(local_block_ids)):
            assert len(local_block_ids[i]) == len(remote_block_ids[i]), (
                f"push block-count mismatch for {request_id} group {i}: "
                f"{len(local_block_ids[i])} local vs "
                f"{len(remote_block_ids[i])} remote blocks"
            )

        # Get descs ids. Pair k writes local region pairs.local[k] into remote
        # region pairs.remote[k] at its cache group's blocks.
        pairs = self._dst_pairs[dst_engine_id]
        remote_block_descs_ids = self._compute_desc_ids(
            block_ids=remote_block_ids,
            dst_num_blocks=self.dst_num_blocks[dst_engine_id],
            block_size_ratio=None,
            physical_blocks_per_logical=remote_info.remote_physical_blocks_per_logical,
            region_num_blocks=self.dst_region_num_blocks[dst_engine_id],
            pairs=(pairs.remote, pairs.group),
            ssm_regions=pairs.remote_ssm_regions,
        )
        local_block_descs_ids = self._compute_desc_ids(
            block_ids=local_block_ids,
            dst_num_blocks=self.dst_num_blocks[self.engine_id],
            block_size_ratio=block_size_ratio,
            physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
            region_num_blocks=self.dst_region_num_blocks[self.engine_id],
            pairs=(pairs.local, pairs.group),
        )

        assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        handle = None
        try:
            handle = self.nixl_wrapper.make_prepped_xfer(
                "WRITE",
                local_xfer_side_handle,
                local_block_descs_ids,
                remote_xfer_side_handle,
                remote_block_descs_ids,
                notif_msg=notif_id,
            )
            self.nixl_wrapper.transfer(handle)
            # Caller tracks the handle (atomically with the request's other
            # writes) so P can free blocks once all of them are done.
            return handle
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Push WRITE submission failed; releasing handle",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            # On the P side this WRITE failure is purely outbound; we
            # don't have a ``_recving_metadata`` entry to invalidate, so
            # we just release the handle and let the engine reschedule
            # via the lease / watchdog.
            with self._sending_transfers_lock:
                self._send_failures.add(request_id)
            if not self._handle_failed_transfer(request_id, handle):
                return handle
            return None

    # --- Notification handling on engine main thread ------------------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / completion notifs forwarded by the writer thread.

        The writer owns ``nixl_wrapper.get_new_notifs`` for push; PUSH_REG
        notifs are handled there. P learns of finished pushes from its WRITE
        handles, so this never reports finished sends.
        """
        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break

            msg = notif.decode("utf-8")
            if msg.startswith("HB:"):
                self._handle_heartbeat(msg[3:])
                continue

            req_id, tp_size = msg.rsplit(":", 1)

            if (meta := self._recving_metadata.get(req_id)) is None:
                # The lease may have expired before the notif arrived.
                self.xfer_stats.record_notification_after_expiry()
                logger.error(
                    "Unrecognized request %s notif (may have expired).", req_id
                )
                continue
            # Consumer waits for one notif per producer rank writing
            # here: pp_size stages * producers-per-consumer (>1 when
            # producer TP > consumer TP; tp_size is the producer TP).
            producers_per_consumer = max(1, int(tp_size) // self.world_size)
            expected_notifs = meta.pp_size * producers_per_consumer
            self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                continue
            del self.consumer_notification_counts_by_req[req_id]
            # P drove the transfer (we own no NIXL handle), so
            # materialise an empty ``_recving_transfers`` entry for
            # ``_pop_done_transfers`` to report done.
            self._recving_transfers.setdefault(req_id, [])
        return set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        # Engine main thread asking for completions: also wake the writer
        # so it gets a chance to drain NIXL notifs (heartbeats, completion
        # notifs, late PUSH_REGs) even if it had been parked.
        self._push_writer_wake.set()

        results = super().get_transfer_results()
        done_sending = results.finished_sending

        # ``_pop_done_transfers`` mutates ``_sending_transfers``; the
        # writer thread also appends to it, so guard the pop.
        with self._sending_transfers_lock:
            done_pushing, failed_pushing = self._pop_done_transfers(
                self._sending_transfers
            )
            # Remember failures until the final sibling WRITE completes.
            self._send_failures.update(failed_pushing)
            successful = {
                req_id
                for req_id in done_pushing - self._send_failures
                if req_id in self._reqs_to_send or req_id in self._reqs_to_process
            }
            self._send_failures.difference_update(done_pushing | done_sending)
        # Expired requests were already reported, even if their WRITEs finish later.
        done_pushing = successful
        for req_id in done_pushing:
            self._reqs_to_send.pop(req_id, None)
            self._reqs_to_process.discard(req_id)
            done_sending.add(req_id)

        # Tell the writer to drop any state it still holds for any
        # request that just finished (push completed) or expired
        # (lease ran out without a D registration ever arriving).
        for req_id in done_sending:
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        return results
