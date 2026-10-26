"""Multi-model prevention hub — concurrent local/enterprise host adapters.

Each model_id gets an isolated UX + optional auto-fitted hypernet. Thread-safe.
shipping_claim always false at the hub boundary.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from core.prevention.auto_fit import auto_fit_hypernet, load_fitted_hypernet
from core.prevention.facade import PreventionUX, PreventionCheckResult
from core.prevention.hf_registry import ensure_hf_model_config, list_prevention_ready_models
from probes.zoo_io import probe_slug


@dataclass
class ModelSlot:
    model_id: str
    slug: str
    ux: PreventionUX = field(default_factory=PreventionUX)
    hypernet_ready: bool = False
    fit_meta: dict[str, Any] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)


class PreventionHub:
    """
    Registry for many HF / local models at once.

      hub = PreventionHub()
      hub.ensure("Qwen/Qwen2.5-1.5B-Instruct", auto_fit=True, device="cpu")
      hub.ensure("HuggingFaceTB/SmolLM2-1.7B-Instruct", auto_fit=True)
      out = hub.check(model_id, completion, evidence=[...])
    """

    def __init__(self) -> None:
        self._slots: dict[str, ModelSlot] = {}
        self._global = threading.RLock()

    def list_models(self) -> list[str]:
        with self._global:
            return sorted(self._slots.keys())

    def ensure(
        self,
        model_id: str,
        *,
        auto_fit: bool = False,
        force_fit: bool = False,
        device: str = "cpu",
        fit_steps: int = 40,
    ) -> ModelSlot:
        ensure_hf_model_config(model_id)
        with self._global:
            slot = self._slots.get(model_id)
            if slot is None:
                slot = ModelSlot(model_id=model_id, slug=probe_slug(model_id))
                self._slots[model_id] = slot
        with slot.lock:
            if auto_fit:
                result = auto_fit_hypernet(
                    model_id, device=device, steps=fit_steps, force=force_fit
                )
                slot.hypernet_ready = result.hypernet_ready
                slot.fit_meta = result.to_dict()
                # Eager-load modules into meta for inspect (weights stay on disk until advise)
                hnet, codebook, meta = load_fitted_hypernet(model_id, device=device)
                if hnet is not None:
                    slot.fit_meta["loaded"] = True
                    slot.fit_meta["late_layer"] = meta.get("late_layer")
                    slot.fit_meta["hypernet_ready"] = bool(meta.get("hypernet_ready"))
                    slot.hypernet_ready = bool(meta.get("hypernet_ready"))
            return slot

    def check(
        self,
        model_id: str,
        text: str,
        *,
        evidence: Optional[list[str]] = None,
        pack_id: str = "grounded",
        allowlist: Optional[list[str]] = None,
        long_context: Optional[str] = None,
        schema: Optional[dict[str, Any]] = None,
        grounded: bool = True,
        auto_ensure: bool = True,
    ) -> dict[str, Any]:
        if auto_ensure and model_id not in self._slots:
            self.ensure(model_id, auto_fit=False)
        slot = self._slots.get(model_id)
        if slot is None:
            raise KeyError(f"model not registered: {model_id}")
        with slot.lock:
            result: PreventionCheckResult = slot.ux.check(
                text,
                pack_id=pack_id,
                evidence=evidence,
                allowlist=allowlist,
                long_context=long_context,
                schema=schema,
                grounded=grounded,
            )
            out = result.to_dict()
            out["model_id"] = model_id
            out["slug"] = slot.slug
            out["hypernet_ready"] = slot.hypernet_ready
            # Eligibility from claim sheet (not zoo fit alone)
            try:
                from core.prevention.claim_sheet import load_claim_sheet

                sheet = load_claim_sheet()
                out["hypernet_eligible"] = bool(sheet.hypernet_eligible)
                out["l0_product_ready"] = bool(sheet.l0_product_ready)
                out["shipping_claim"] = bool(sheet.shipping_claim)
            except Exception:
                out["hypernet_eligible"] = False
                out["l0_product_ready"] = False
                out["shipping_claim"] = False
            # Advise-only unless claim-sheet eligible; L0 still precedes L1
            if result.abstain and (slot.hypernet_ready or out.get("hypernet_eligible")):
                if out.get("hypernet_eligible"):
                    out["hypernet_advise"] = "eligible_but_l0_precedes_l1"
                else:
                    out["hypernet_advise"] = "zoo_ready_not_claim_eligible"
            return out

    def fit_all(
        self,
        model_ids: list[str],
        *,
        device: str = "cpu",
        steps: int = 40,
        force: bool = False,
        parallel: bool = True,
        max_workers: int = 2,
    ) -> list[dict[str, Any]]:
        """Fit several hosts. Parallel enroll is safe — each model_id has its own RLock + zoo path."""
        ids = list(model_ids)
        if not ids:
            return []
        if not parallel or len(ids) == 1:
            return [
                dict(
                    self.ensure(
                        mid, auto_fit=True, force_fit=force, device=device, fit_steps=steps
                    ).fit_meta
                )
                for mid in ids
            ]

        from concurrent.futures import ThreadPoolExecutor, as_completed

        results: list[dict[str, Any]] = []
        workers = max(1, min(max_workers, len(ids)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    self.ensure,
                    mid,
                    auto_fit=True,
                    force_fit=force,
                    device=device,
                    fit_steps=steps,
                ): mid
                for mid in ids
            }
            for fut in as_completed(futs):
                mid = futs[fut]
                try:
                    slot = fut.result()
                    results.append(dict(slot.fit_meta))
                except Exception as exc:  # noqa: BLE001 — surface per-model failure
                    results.append(
                        {
                            "model_id": mid,
                            "status": "error",
                            "error": str(exc),
                            "hypernet_ready": False,
                            "shipping_claim": False,
                        }
                    )
        return results

    def status(self) -> dict[str, Any]:
        with self._global:
            base: dict[str, Any] = {
                "n_models": len(self._slots),
                "models": {
                    mid: {
                        "slug": s.slug,
                        "hypernet_ready": s.hypernet_ready,
                        "fit": {
                            k: s.fit_meta.get(k)
                            for k in ("status", "mean_loss", "hypernet_ready", "path")
                        },
                    }
                    for mid, s in self._slots.items()
                },
                "layer_config_models": list_prevention_ready_models()[:50],
                "shipping_claim": False,
                "hypernet_eligible": False,
                "l0_product_ready": False,
            }
        try:
            from core.prevention.claim_sheet import load_claim_sheet

            sheet = load_claim_sheet()
            base["shipping_claim"] = bool(sheet.shipping_claim)
            base["hypernet_eligible"] = bool(sheet.hypernet_eligible)
            base["l0_product_ready"] = bool(sheet.l0_product_ready)
            base["standing_claim"] = sheet.standing_claim
        except Exception:
            pass
        return base


# Process-wide default hub for local multi-model hosts
_HUB: Optional[PreventionHub] = None
_HUB_LOCK = threading.Lock()


def get_hub() -> PreventionHub:
    global _HUB
    with _HUB_LOCK:
        if _HUB is None:
            _HUB = PreventionHub()
        return _HUB
