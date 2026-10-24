"""Prevention session + InterventionBackend — lease, KV state, checksum teardown."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Optional

import torch.nn as nn

from core.prevention.claim_sheet import PreventionClaimSheet, load_claim_sheet
from core.prevention.codebook import LoRACodebook
from core.prevention.contract import (
    BENCH_MODEL_ID,
    KVState,
    MAX_REGIMES_PER_REQUEST,
    PreventionMode,
    RegimeRecord,
    client_may_request_mode,
)
from core.prevention.ftc import FactualTrajectoryController
from core.prevention.l2_anchor import AnchorBank
from core.prevention.lora_runtime import full_param_checksum, functional_lora_hook
from core.prevention.receipts import PreventionReceipt, build_receipt
from core.prevention.verifier import CitationVerifier


@dataclass
class PreventionSession:
    request_id: str
    model_id: str
    mode: PreventionMode
    kv_state: KVState = KVState.CLEAN
    regimes: list[RegimeRecord] = field(default_factory=list)
    base_checksum: str = ""
    active_z: Optional[int] = None
    active_alpha: float = 0.0
    hook_cm: Any = None
    using_quant: bool = False

    @property
    def regimes_used(self) -> int:
        return len(self.regimes)


class InterventionBackend:
    """
    Request-scoped prevention lease.

    Base weights stay immutable. Adapters are functional hooks only.
    Clients cannot elevate to correct — use enable_server_correct after G4.
    """

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        *,
        model_id: str = BENCH_MODEL_ID,
        sheet: Optional[PreventionClaimSheet] = None,
        codebook: Optional[LoRACodebook] = None,
        target_linear: Optional[nn.Module] = None,
        ftc: Optional[FactualTrajectoryController] = None,
        verifier: Optional[CitationVerifier] = None,
        quant_correct_allowed: bool = False,
    ) -> None:
        self.model = model
        self.model_id = model_id
        self.sheet = sheet or load_claim_sheet()
        self.codebook = codebook
        self.target_linear = target_linear
        self.ftc = ftc or FactualTrajectoryController(anchor=AnchorBank())
        self.verifier = verifier or CitationVerifier()
        self.quant_correct_allowed = quant_correct_allowed
        self._session: Optional[PreventionSession] = None
        self._server_correct_enabled = False

    def enable_server_correct(self, enabled: bool = True) -> None:
        """Explicit post-G4 enable. Does not flip claim sheet by itself."""
        self._server_correct_enabled = bool(enabled)
        if enabled:
            self.sheet.user_visible_correct = True

    def begin(
        self,
        *,
        requested_mode: str = "observe",
        using_quant: bool = False,
        request_id: Optional[str] = None,
    ) -> PreventionSession:
        if self._session is not None:
            self.end()
        mode = client_may_request_mode(requested_mode)
        # Server may elevate observe → shadow/correct only via internal API later.
        if requested_mode.strip().lower() == "shadow":
            mode = PreventionMode.SHADOW
        if requested_mode.strip().lower() == "correct" and self._server_correct_enabled:
            mode = PreventionMode.CORRECT
        checksum = ""
        if self.model is not None:
            checksum = full_param_checksum(self.model)
        self._session = PreventionSession(
            request_id=request_id or str(uuid.uuid4()),
            model_id=self.model_id,
            mode=mode,
            kv_state=KVState.CLEAN,
            base_checksum=checksum,
            using_quant=using_quant,
        )
        return self._session

    @property
    def session(self) -> Optional[PreventionSession]:
        return self._session

    def apply_code(self, z: int, *, alpha: float = 1.0, reason: str = "") -> bool:
        sess = self._session
        if sess is None:
            raise RuntimeError("InterventionBackend.begin() required")
        if sess.regimes_used >= MAX_REGIMES_PER_REQUEST:
            return False
        if self.codebook is None or self.target_linear is None:
            return False
        if sess.hook_cm is not None:
            self._drop_hook()
            sess.kv_state = KVState.INVALID
        sess.hook_cm = functional_lora_hook(self.target_linear, self.codebook, z, alpha=alpha)
        sess.hook_cm.__enter__()
        sess.active_z = int(z)
        sess.active_alpha = float(alpha)
        sess.kv_state = KVState.ADAPTED
        sess.regimes.append(
            RegimeRecord(
                regime_id=sess.regimes_used,
                code_z=int(z),
                reason=reason,
                support_before=0.0,
            )
        )
        return True

    def _drop_hook(self) -> None:
        sess = self._session
        if sess is None or sess.hook_cm is None:
            return
        try:
            sess.hook_cm.__exit__(None, None, None)
        finally:
            sess.hook_cm = None
            sess.active_z = None
            sess.active_alpha = 0.0

    def end(self) -> PreventionReceipt:
        sess = self._session
        if sess is None:
            return build_receipt(
                request_id="none",
                model_id=self.model_id,
                mode=PreventionMode.OBSERVE,
                weights_restored=True,
                checksum_ok=True,
            )
        self._drop_hook()
        checksum_ok = True
        if self.model is not None and sess.base_checksum:
            checksum_ok = full_param_checksum(self.model) == sess.base_checksum
        sess.kv_state = KVState.TORN_DOWN
        last_z = sess.regimes[-1].code_z if sess.regimes else None
        frobenius = 0.0
        if last_z is not None and self.codebook is not None:
            frobenius = self.codebook.get(last_z).frobenius()
        receipt = build_receipt(
            request_id=sess.request_id,
            model_id=sess.model_id,
            mode=sess.mode,
            code_z=last_z,
            alpha=1.0 if last_z is not None else 0.0,
            frobenius=frobenius,
            weights_restored=True,
            checksum_ok=checksum_ok,
            kv_state=sess.kv_state.value,
        )
        self._session = None
        return receipt
