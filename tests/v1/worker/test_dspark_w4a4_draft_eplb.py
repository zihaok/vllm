# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_DSV41_FLASHINFER_W4A4_DRAFT=1 keeps the DeepSeek-V4.1 DSpark draft out
of EPLB at every stage (draft EPLB resolution, the draft's parallel config and
EPLB registration) while the target keeps EPLB: the FlashInfer SM107 W4A4
draft experts cannot follow an EPLB rearrangement."""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.config.parallel import EPLBConfig
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.eplb_utils import EPLBController, draft_model_supports_eplb
from vllm.v1.worker.gpu.spec_decode.dspark import config as dspark_config
from vllm.v1.worker.gpu.spec_decode.dspark.config import (
    DSparkSpeculatorConfig,
    dspark_draft_supports_eplb,
    dspark_draft_uses_flashinfer_w4a4,
)
from vllm.v1.worker.gpu.spec_decode.dspark.utils import _get_dspark_parallel_config

pytestmark = pytest.mark.skip_global_cleanup


def _draft_model_config(model_type: str = "deepseek_v41") -> SimpleNamespace:
    return SimpleNamespace(
        model="dspark", hf_config=SimpleNamespace(model_type=model_type)
    )


def _set_w4a4_draft(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    # Patch the module's envs rather than os.environ: env reads may be cached.
    monkeypatch.setattr(
        dspark_config,
        "envs",
        SimpleNamespace(VLLM_DSV41_FLASHINFER_W4A4_DRAFT=enabled),
    )


def _set_platform(monkeypatch: pytest.MonkeyPatch, *, sm107: bool) -> None:
    is_device_capability = current_platform.is_device_capability

    def fake_is_device_capability(capability, device_id: int = 0) -> bool:
        # Only the Rubin (SM107) query is faked.
        if capability == (10, 7):
            return sm107
        return is_device_capability(capability, device_id=device_id)

    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        current_platform, "is_device_capability", fake_is_device_capability
    )


@pytest.mark.parametrize(
    ("w4a4_draft", "model_type", "sm107", "uses_w4a4", "supports_eplb"),
    [
        # The x24 disaggregated decode server: no draft EPLB.
        (True, "deepseek_v41", True, True, False),
        # Everything else keeps upstream's draft EPLB decision.
        (False, "deepseek_v41", True, False, True),
        (True, "deepseek_v41", False, False, True),
        (True, "deepseek_v4", True, False, True),
        (True, "qwen3", True, False, False),
    ],
)
def test_draft_eplb_gates_follow_w4a4_draft(
    monkeypatch: pytest.MonkeyPatch,
    w4a4_draft: bool,
    model_type: str,
    sm107: bool,
    uses_w4a4: bool,
    supports_eplb: bool,
):
    _set_w4a4_draft(monkeypatch, w4a4_draft)
    _set_platform(monkeypatch, sm107=sm107)
    draft = _draft_model_config(model_type)

    assert dspark_draft_uses_flashinfer_w4a4(draft) is uses_w4a4
    # The draft's parallel config (load_dspark_model).
    assert dspark_draft_supports_eplb(draft) is supports_eplb
    # Draft EPLB resolution (SpeculativeConfig).
    assert DSparkSpeculatorConfig.supports_draft_eplb(draft) is supports_eplb
    # EPLB registration (EPLBController.maybe_register_speculator).
    spec = fake_speculative_config(
        method="dspark", draft_enable_eplb=True, draft_model_config=draft
    )
    assert draft_model_supports_eplb(spec, object()) is supports_eplb


def _write_deepseek_v41_config(path: Path) -> ModelConfig:
    # As in tests/test_config.py.
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    hf_config = DeepseekV41Config(
        architectures=["DeepseekV4ForCausalLM"],
        text_config={
            "hidden_size": 768,
            "num_hidden_layers": 2,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3,
            "n_shared_experts": 1,
            "moe_intermediate_size": 128,
            "num_attention_heads": 12,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": 4096,
        },
    )
    hf_config.save_pretrained(path)
    return ModelConfig(model=str(path), tokenizer_mode="skip", max_model_len=2048)


def _eplb_parallel_config(draft_num_redundant_experts: int | None) -> ParallelConfig:
    return ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(
            num_redundant_experts=4,
            draft_num_redundant_experts=draft_num_redundant_experts,
        ),
        distributed_executor_backend="mp",
    )


def test_w4a4_draft_resolves_no_draft_eplb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _set_w4a4_draft(monkeypatch, True)
    _set_platform(monkeypatch, sm107=True)
    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    target_model_config = _write_deepseek_v41_config(tmp_path / "target")
    target_parallel_config = _eplb_parallel_config(None)
    target_model_config.verify_with_parallel_config(target_parallel_config)

    speculative_config = SpeculativeConfig(
        method="dspark",
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
    )

    # As for any draft without EPLB: no draft redundant-expert count.
    assert speculative_config.resolved_draft_num_redundant_experts is None
    assert target_parallel_config.enable_eplb
    assert target_parallel_config.eplb_config.num_redundant_experts == 4

    # An explicit draft count asks for draft EPLB, which this draft can't do.
    with pytest.raises(ValueError, match="requires a MoE draft that supports EPLB"):
        SpeculativeConfig(
            method="dspark",
            num_speculative_tokens=1,
            target_model_config=target_model_config,
            target_parallel_config=_eplb_parallel_config(0),
        )


@dataclass(slots=True)
class _FakeEPLBConfig:
    num_redundant_experts: int = 16


@dataclass(slots=True)
class _FakeParallelConfig:
    pipeline_parallel_size: int = 1
    tensor_parallel_size: int = 1
    enable_eplb: bool = True
    eplb_config: _FakeEPLBConfig = field(default_factory=_FakeEPLBConfig)
    enable_elastic_ep: bool = False


def test_w4a4_draft_parallel_config_has_no_eplb(monkeypatch: pytest.MonkeyPatch):
    _set_w4a4_draft(monkeypatch, True)
    _set_platform(monkeypatch, sm107=True)
    target = _FakeParallelConfig()

    draft = _get_dspark_parallel_config(
        target, tensor_parallel_size=1, draft_model_config=_draft_model_config()
    )

    assert not draft.enable_eplb
    assert draft.eplb_config.num_redundant_experts == 0
    assert not draft.enable_elastic_ep
    assert target.enable_eplb
    assert target.eplb_config.num_redundant_experts == 16


class _FakeEplbState:
    def __init__(self, parallel_config, device: torch.device):
        self.add_model_calls: list[str | None] = []

    def add_model(self, model, model_config, *, model_name=None) -> None:
        self.add_model_calls.append(model_name)


def test_w4a4_draft_is_not_registered_with_eplb(monkeypatch: pytest.MonkeyPatch):
    _set_w4a4_draft(monkeypatch, True)
    _set_platform(monkeypatch, sm107=True)
    monkeypatch.setattr("vllm.v1.worker.gpu.eplb_utils.EplbState", _FakeEplbState)
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.eplb_utils.get_mixture_of_experts_model",
        lambda model: model,
    )
    spec = fake_speculative_config(
        method="dspark",
        draft_enable_eplb=True,
        draft_model_config=_draft_model_config(),
    )
    controller = EPLBController(
        SimpleNamespace(enable_eplb=True, enable_elastic_ep=False),
        torch.device("cpu"),
    )
    controller.prepare_load()
    speculator = SimpleNamespace(model=SimpleNamespace(), eplb_state=None)

    def set_eplb_state(state) -> None:
        speculator.eplb_state = state

    speculator.set_eplb_state = set_eplb_state

    assert not controller.maybe_register_speculator(
        speculator, spec, load_dummy_weights=False
    )
    assert isinstance(controller.state, _FakeEplbState)
    assert controller.state.add_model_calls == []
    assert speculator.eplb_state is None


def test_w4a4_draft_experts_refuse_eplb():
    w4a4 = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.flashinfer_sm107_w4a4_draft"
    )
    experts_cls = w4a4.FlashInferSm107W4A4DraftExperts
    prefix = "model.layers.40.ffn.experts"

    # Refused before anything is allocated.
    eplb_on = SimpleNamespace(parallel_config=SimpleNamespace(enable_eplb=True))
    with pytest.raises(RuntimeError, match="do not support EPLB"):
        experts_cls(eplb_on, prefix=prefix)

    # And never registered with EPLB.
    experts = object.__new__(experts_cls)
    torch.nn.Module.__init__(experts)
    experts.prefix = prefix
    with pytest.raises(RuntimeError, match="cannot be registered with EPLB"):
        experts.set_eplb_state(
            moe_layer_idx=0,
            expert_load_view=None,
            logical_to_physical_map=None,
            logical_replica_count=None,
        )
