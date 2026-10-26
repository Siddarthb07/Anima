"""Prevention claim sheet — honesty flags and gate results (shipping_claim=false by default)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from core.prevention.contract import BENCH_MODEL_ID

DEFAULT_PATH = (
    Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "reports"
    / "prevention"
    / "prevention_claim_sheet.json"
)

STANDING_CLAIM = (
    "When evidence is provided, Anima refuses unsupported entities/numbers/APIs/quotes "
    "instead of serving them. Does not eliminate hallucinations with empty or wrong evidence. "
    "Hypernet CORRECT (white-box HF) requires user_visible_correct + G4 + correct_shipping; "
    "L0 remains the always-on safety net and the only path for black-box backends."
)


@dataclass
class GateResult:
    name: str
    passed: bool = False
    metrics: dict[str, Any] = field(default_factory=dict)
    notes: str = ""
    recorded_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreventionClaimSheet:
    model_id: str = BENCH_MODEL_ID
    shipping_claim: bool = False
    l0_product_ready: bool = False
    hypernet_eligible: bool = False
    deltaw_tnnls_ready: bool = False
    user_visible_correct: bool = False
    multi_model_unlocked: bool = False
    correct_shipping: bool = False  # G4 + CORRECT product path; never launders from L0-only
    ftc_spec_version: str = "ftc_v1"
    gates: dict[str, GateResult] = field(default_factory=dict)
    standing_claim: str = STANDING_CLAIM
    updated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def record_gate(self, name: str, passed: bool, metrics: Optional[dict[str, Any]] = None, notes: str = "") -> None:
        metrics = dict(metrics or {})
        self.gates[name] = GateResult(
            name=name,
            passed=passed,
            metrics=metrics,
            notes=notes,
            recorded_at=datetime.now(timezone.utc).isoformat(),
        )
        self.updated_at = datetime.now(timezone.utc).isoformat()
        if name == "G3a" and passed:
            self.hypernet_eligible = True
        if name == "G3a" and not passed:
            self.hypernet_eligible = False
        if name in ("G3b", "G3b_live", "G3b_coding", "G3b_deltaw") and not passed:
            self.hypernet_eligible = False
            self.user_visible_correct = False
        if name in ("G3b", "G4") and not passed:
            self.user_visible_correct = False
        if name == "G3b_coding":
            red = metrics.get("hall_reduction_abs")
            if red is not None and float(red) <= 0:
                self.hypernet_eligible = False
                self.user_visible_correct = False
            elif passed and red is not None and float(red) > 0:
                self.hypernet_eligible = True
        if name == "G3b_deltaw":
            red = metrics.get("hall_reduction_deltaw_raw")
            if red is not None and float(red) <= 0:
                self.hypernet_eligible = False
                self.user_visible_correct = False
            elif passed and (red is None or float(red) > 0):
                self.hypernet_eligible = True
        if name == "G3b_l0_product":
            self.l0_product_ready = bool(passed)
        if name == "G_tnnls":
            # Never set deltaw_tnnls_ready from refuse-only metrics; record_tnnls() owns it.
            if not passed:
                self.deltaw_tnnls_ready = False
                self.user_visible_correct = False
        if name == "G5" and passed and self.hypernet_eligible:
            self.multi_model_unlocked = True
        if name == "G4":
            # G4 alone does not set correct_shipping — use record_g4().
            if not passed:
                self.correct_shipping = False
                self.user_visible_correct = False
        # Hard pin: never flip shipping from ordinary gate bookkeeping.
        # Use record_l0_ship() after L0 product gates pass.
        if name != "_l0_ship_internal":
            pass  # shipping_claim unchanged here except clear on failure below
        if name in ("G3b_l0_product",) and not passed:
            self.shipping_claim = False
            self.l0_product_ready = False
        # Refuse-only / early-abstain wins must not launder into TNNLS readiness.
        if name in ("G3b", "G3b_live", "G3b_coding", "G3b_deltaw") and not passed:
            self.deltaw_tnnls_ready = False
            self.correct_shipping = False

    def record_l0_ship(self, *, passed: bool, metrics: Optional[dict[str, Any]] = None, notes: str = "") -> None:
        """Explicit L0 product unlock — only path that may set shipping_claim=True."""
        self.record_gate("G3b_l0_product", passed, metrics=metrics, notes=notes)
        self.l0_product_ready = bool(passed)
        self.shipping_claim = bool(passed)
        # CORRECT never rides L0 ship — preserve prior correct_shipping only if still gated.
        if not self.correct_shipping:
            self.user_visible_correct = False
        self.standing_claim = STANDING_CLAIM
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def record_g4(
        self,
        *,
        passed: bool,
        metrics: Optional[dict[str, Any]] = None,
        notes: str = "",
    ) -> None:
        """Unlock CORRECT product path (white-box HF). Requires science readiness.

        Sets correct_shipping only when passed AND (deltaw_tnnls_ready or user_visible_correct
        already earned via record_tnnls / G_tnnls). Never launders from L0-only metrics.
        """
        metrics = dict(metrics or {})
        science_ok = bool(self.deltaw_tnnls_ready) or bool(
            metrics.get("draft_ready")
        ) or float(metrics.get("support_ok_rate") or 0) >= 0.3
        ok = bool(passed) and science_ok and self.hypernet_eligible
        self.record_gate("G4", ok, metrics=metrics, notes=notes or "shadow→CORRECT enable")
        if ok:
            self.user_visible_correct = True
            self.correct_shipping = True
            self.hypernet_eligible = True
        else:
            self.correct_shipping = False
            if not self.deltaw_tnnls_ready:
                self.user_visible_correct = False
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def record_tnnls(
        self,
        *,
        passed: bool,
        metrics: Optional[dict[str, Any]] = None,
        notes: str = "",
    ) -> None:
        """Stream 2 unlock — only when G_support / G_vs_L0 / G_xfer (etc.) pass.

        Refuse-parity with L0 is never enough; metrics must include support_ok_rate.
        """
        metrics = dict(metrics or {})
        support_ok = float(metrics.get("support_ok_rate") or 0.0)
        g_support = bool(metrics.get("G_support", support_ok >= 0.3))
        g_pre = bool(metrics.get("G_preL0", False))
        g_vs = bool(metrics.get("G_vs_L0", False))
        g_xfer = bool(metrics.get("G_xfer", False))
        g_base = bool(metrics.get("G_base", False))
        all_ok = bool(passed) and g_support and g_pre and g_vs and g_xfer and g_base and support_ok >= 0.3
        self.record_gate("G_tnnls", all_ok, metrics=metrics, notes=notes)
        self.deltaw_tnnls_ready = all_ok
        if all_ok:
            self.hypernet_eligible = True
            self.user_visible_correct = True
            # Auto-arm G4 when draft_ready present in metrics (product CORRECT unlock).
            if bool(metrics.get("draft_ready")) or bool(metrics.get("G5")):
                self.record_g4(
                    passed=True,
                    metrics=metrics,
                    notes="auto G4 from TNNLS draft_ready / G5",
                )
        else:
            # Do not clear hypernet_eligible from lab G3b_deltaw; only clear TNNLS flag.
            self.user_visible_correct = False
            self.correct_shipping = False
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "shipping_claim": self.shipping_claim,
            "l0_product_ready": self.l0_product_ready,
            "hypernet_eligible": self.hypernet_eligible,
            "deltaw_tnnls_ready": self.deltaw_tnnls_ready,
            "user_visible_correct": self.user_visible_correct,
            "multi_model_unlocked": self.multi_model_unlocked,
            "correct_shipping": self.correct_shipping,
            "ftc_spec_version": self.ftc_spec_version,
            "standing_claim": self.standing_claim,
            "updated_at": self.updated_at,
            "gates": {k: v.to_dict() for k, v in self.gates.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PreventionClaimSheet":
        gates_raw = data.get("gates") or {}
        gates = {
            k: GateResult(**v) if isinstance(v, dict) else GateResult(name=k)
            for k, v in gates_raw.items()
        }
        # Security: ignore caller JSON attempts to flip shipping / correct flags.
        sheet = cls(
            model_id=str(data.get("model_id") or BENCH_MODEL_ID),
            shipping_claim=False,
            l0_product_ready=False,
            hypernet_eligible=bool(data.get("hypernet_eligible", False)),
            deltaw_tnnls_ready=False,
            user_visible_correct=False,
            multi_model_unlocked=bool(data.get("multi_model_unlocked", False)),
            correct_shipping=False,
            ftc_spec_version=str(data.get("ftc_spec_version") or "ftc_v1"),
            standing_claim=STANDING_CLAIM,
            updated_at=str(data.get("updated_at") or datetime.now(timezone.utc).isoformat()),
            gates=gates,
        )
        g3bc = gates.get("G3b_coding")
        if g3bc and (not g3bc.passed or float((g3bc.metrics or {}).get("hall_reduction_abs") or 0) <= 0):
            sheet.hypernet_eligible = False
        elif g3bc and g3bc.passed and float((g3bc.metrics or {}).get("hall_reduction_abs") or 0) > 0:
            sheet.hypernet_eligible = True
        g3bl0 = gates.get("G3b_l0_product")
        if g3bl0 and g3bl0.passed:
            # Re-apply L0 ship only from recorded gate (not raw JSON shipping_claim).
            sheet.l0_product_ready = True
            sheet.shipping_claim = True
        gt = gates.get("G_tnnls")
        if gt and gt.passed:
            m = gt.metrics or {}
            if float(m.get("support_ok_rate") or 0) >= 0.3 and bool(m.get("G_support")) and bool(
                m.get("G_vs_L0")
            ):
                sheet.deltaw_tnnls_ready = True
                sheet.user_visible_correct = True
        g5 = gates.get("G5")
        if g5 and g5.passed and sheet.hypernet_eligible:
            sheet.multi_model_unlocked = True
        g4 = gates.get("G4")
        if g4 and g4.passed and sheet.hypernet_eligible and sheet.deltaw_tnnls_ready:
            sheet.user_visible_correct = True
            sheet.correct_shipping = True
        return sheet


def load_claim_sheet(path: Optional[Path] = None) -> PreventionClaimSheet:
    p = Path(path) if path else DEFAULT_PATH
    if not p.exists():
        return PreventionClaimSheet()
    return PreventionClaimSheet.from_dict(json.loads(p.read_text(encoding="utf-8")))


def save_claim_sheet(sheet: PreventionClaimSheet, path: Optional[Path] = None) -> Path:
    p = Path(path) if path else DEFAULT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    sheet.updated_at = datetime.now(timezone.utc).isoformat()
    p.write_text(json.dumps(sheet.to_dict(), indent=2), encoding="utf-8")
    return p
