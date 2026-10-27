from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

from core.defaults import DEFAULT_CAUSAL_LM


def _default_api_port() -> int:
    return int(os.environ.get("ANIMA_API_PORT", "8010"))


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="anima")
    sub = parser.add_subparsers(dest="cmd", required=True)

    api_p = sub.add_parser("api", help="Run FastAPI server")
    api_p.add_argument("--host", default="127.0.0.1")
    api_p.add_argument("--port", type=int, default=None)

    smoke_p = sub.add_parser("smoke", help="Tiny extractor smoke test")
    smoke_p.add_argument("--model", default=DEFAULT_CAUSAL_LM)
    smoke_p.add_argument("--prompt", default="Hello")

    train_p = sub.add_parser("train", help="Train Narratives-aligned probe")
    train_p.add_argument("--model", default=DEFAULT_CAUSAL_LM)
    train_p.add_argument("--narratives-root", required=True)
    train_p.add_argument(
        "--target-mode",
        default="pca",
        choices=["pca", "atlas", "tribe_distill", "blend"],
        help="pca/atlas: Narratives targets; tribe_distill/blend: same + tribe projection save",
    )
    train_p.add_argument("--roi-npz", default=None)

    train_text_p = sub.add_parser("train-text", help="Train GoEmotions text probe")
    train_text_p.add_argument("--model", default="distilgpt2")
    train_text_p.add_argument("--max-samples", type=int, default=1500)
    train_text_p.add_argument("--epochs", type=int, default=12)
    train_text_p.add_argument("--device", default="cpu")

    train_all_p = sub.add_parser("train-text-all", help="Train GoEmotions probes for CPU model tier")
    train_all_p.add_argument("--tier", default="cpu", choices=["cpu", "large", "all"])
    train_all_p.add_argument("--max-samples", type=int, default=None)

    validate_p = sub.add_parser("validate", help="Steering / hedge validation")
    validate_p.add_argument("--model", default=DEFAULT_CAUSAL_LM)
    validate_p.add_argument("--prompt", default="I am not sure, but perhaps it might be fine.")
    validate_p.add_argument("--volatility", action="store_true", help="Compare valence std none vs dampen")

    bench_p = sub.add_parser("benchmark", help="Run benchmark suite")
    bench_p.add_argument("--model", default=DEFAULT_CAUSAL_LM)
    bench_p.add_argument("--tiers", default="internal")

    boot_p = sub.add_parser("bootstrap", help="First-time install: data, probes, tests")
    boot_p.add_argument("--skip-train", action="store_true")
    boot_p.add_argument("--skip-tests", action="store_true")

    zoo_p = sub.add_parser("train-zoo", help="Train text+brain probes for OSS model tier")
    zoo_p.add_argument("--tier", default="cpu", choices=["cpu", "large", "all"])
    zoo_p.add_argument("--text-only", action="store_true")

    prevent_p = sub.add_parser(
        "prevent",
        help="Evidence-bound prevention (L0 guard; HF CORRECT when correct_shipping)",
    )
    prevent_sub = prevent_p.add_subparsers(dest="prevent_cmd", required=True)
    pcheck = prevent_sub.add_parser("check", help="Check completion text vs evidence → display_text")
    pcheck.add_argument("--text", required=True)
    pcheck.add_argument("--evidence", action="append", default=[])
    pcheck.add_argument("--evidence-file", default=None)
    pcheck.add_argument("--allow", action="append", default=[])
    pcheck.add_argument(
        "--pack",
        default="grounded",
        help="grounded|coding|cite|entity|numeric|quote|tool_schema|contradiction",
    )
    pcheck.add_argument("--schema-file", default=None)
    pcheck.add_argument("--ungrounded", action="store_true")
    pcheck.add_argument("--fail-on-abstain", action="store_true")
    pcheck.add_argument("--long-context-file", default=None, help="Long context file to compact into evidence")
    pcheck.add_argument("--model", default=None, help="Optional model id (registers in multi-model hub)")

    pfit = prevent_sub.add_parser("fit", help="Auto-fit codebook hypernet for a HF model (per-model zoo)")
    pfit.add_argument("--model", required=True)
    pfit.add_argument("--device", default="cpu")
    pfit.add_argument("--steps", type=int, default=40)
    pfit.add_argument("--force", action="store_true")

    phub = prevent_sub.add_parser("hub-status", help="Show multi-model prevention hub status")
    phub_fit = prevent_sub.add_parser("hub-fit", help="Fit hypernet for several models (concurrent)")
    phub_fit.add_argument("--models", nargs="+", required=True)
    phub_fit.add_argument("--device", default="cpu")
    phub_fit.add_argument("--steps", type=int, default=30)
    phub_fit.add_argument("--force", action="store_true")
    phub_fit.add_argument("--parallel", action="store_true", default=True)
    phub_fit.add_argument("--no-parallel", action="store_false", dest="parallel")
    phub_fit.add_argument("--max-workers", type=int, default=2)

    pgen = prevent_sub.add_parser(
        "generate",
        help="White-box HF L0→L2→L1 generate (server-gated correct_shipping)",
    )
    pgen.add_argument("--model", required=True)
    pgen.add_argument("--prompt", required=True)
    pgen.add_argument("--evidence", action="append", default=[])
    pgen.add_argument("--evidence-file", default=None)
    pgen.add_argument("--allow", action="append", default=[])
    pgen.add_argument("--pack", default="coding")
    pgen.add_argument("--device", default="cpu")
    pgen.add_argument("--max-new-tokens", type=int, default=64)
    pgen.add_argument("--mode", default="correct", choices=["correct", "observe", "abstain"])

    unlock = prevent_sub.add_parser("unlock-g4", help="Record G4 from science sheet if eligible")

    args = parser.parse_args(argv)

    if args.cmd == "api":
        import uvicorn

        port = args.port if args.port is not None else _default_api_port()
        uvicorn.run("api.server:app", host=args.host, port=port, reload=False)
    elif args.cmd == "smoke":
        from core.extractor import ActivationExtractor

        ex = ActivationExtractor(args.model)
        rows = ex.extract(args.prompt, max_new_tokens=4)
        print("tokens:", len(rows))
        ex.cleanup()
    elif args.cmd == "train":
        from core.extractor import ActivationExtractor
        from probes.train import train_probe
        from probes.zoo_io import probe_slug

        ex = ActivationExtractor(args.model)
        slug = probe_slug(args.model)
        mode = args.target_mode
        if mode in ("tribe_distill", "blend"):
            mode = "pca"
        _, meta = train_probe(
            ex,
            args.narratives_root,
            slug,
            target_mode=mode,
            roi_npz_path=args.roi_npz,
        )
        if args.target_mode in ("tribe_distill", "blend"):
            meta["tribe_training_mode"] = args.target_mode
        print(meta)
        ex.cleanup()
    elif args.cmd == "train-text":
        from probes.train_text import train_text_probe
        from probes.zoo_io import probe_slug, save_probe_bundle

        os.environ.setdefault("ANIMA_FORCE_CPU", "1" if args.device == "cpu" else "0")
        probe, meta = train_text_probe(
            args.model,
            max_samples=args.max_samples,
            epochs=args.epochs,
            device=args.device,
        )
        path = save_probe_bundle(probe, probe_slug(args.model), meta, suffix="_text")
        print("Saved", path)
    elif args.cmd == "train-text-all":
        import subprocess
        import sys

        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent.parent / "scripts" / "train_text_zoo_all.py"),
            "--tier",
            args.tier,
        ]
        if args.max_samples is not None:
            cmd.extend(["--max-samples", str(args.max_samples)])
        subprocess.run(cmd, check=False)
    elif args.cmd == "validate":
        from core.extractor import ActivationExtractor
        from probes.linear_probe import AffectProbe
        from probes.validate import validate_volatility_ablation, validate_with_controls
        from probes.zoo_io import load_probe_into

        ex = ActivationExtractor(args.model)
        probe = AffectProbe(ex.hidden_dim, len(ex.layer_indices))
        load_probe_into(probe, args.model)
        if args.volatility:
            print(validate_volatility_ablation(ex, probe, args.prompt))
        else:
            print(validate_with_controls(ex, probe, args.prompt))
        ex.cleanup()
    elif args.cmd == "benchmark":
        from benchmarks.run_all import main as bench_main
        import sys

        sys.argv = ["run_all", "--model", args.model, "--tiers", args.tiers]
        bench_main()
    elif args.cmd == "bootstrap":
        import subprocess
        import sys

        cmd = [sys.executable, str(Path(__file__).resolve().parent.parent / "scripts" / "bootstrap.py")]
        if args.skip_train:
            cmd.append("--skip-train")
        if args.skip_tests:
            cmd.append("--skip-tests")
        raise SystemExit(subprocess.call(cmd))
    elif args.cmd == "train-zoo":
        import subprocess
        import sys

        cmd = [sys.executable, str(Path(__file__).resolve().parent.parent / "scripts" / "train_zoo_full.py"), "--tier", args.tier]
        if args.text_only:
            cmd.append("--text-only")
        raise SystemExit(subprocess.call(cmd))
    elif args.cmd == "prevent":
        import json
        import sys

        from core.prevention.facade import PreventionUX
        from core.prevention.hub import get_hub

        if args.prevent_cmd == "check":
            evid: List[str] = list(args.evidence or [])
            if args.evidence_file:
                evid.extend(Path(args.evidence_file).read_text(encoding="utf-8").splitlines())
            long_ctx = None
            if args.long_context_file:
                long_ctx = Path(args.long_context_file).read_text(encoding="utf-8")
            schema = None
            if args.schema_file:
                schema = json.loads(Path(args.schema_file).read_text(encoding="utf-8"))
            if args.model:
                hub = get_hub()
                hub.ensure(args.model, auto_fit=False)
                out = hub.check(
                    args.model,
                    args.text,
                    evidence=evid,
                    pack_id=args.pack,
                    allowlist=list(args.allow or []),
                    long_context=long_ctx,
                    schema=schema,
                    grounded=not args.ungrounded,
                )
                print(json.dumps(out, indent=2))
                raise SystemExit(1 if out.get("abstain") and args.fail_on_abstain else 0)
            result = PreventionUX().check(
                args.text,
                pack_id=args.pack,
                evidence=evid,
                allowlist=list(args.allow or []),
                schema=schema,
                grounded=not args.ungrounded,
                long_context=long_ctx,
                use_eval_markers=False,
            )
            print(json.dumps(result.to_dict(), indent=2))
            raise SystemExit(1 if result.abstain and args.fail_on_abstain else 0)
        if args.prevent_cmd == "fit":
            from core.prevention.auto_fit import auto_fit_hypernet

            fit = auto_fit_hypernet(
                args.model, device=args.device, steps=args.steps, force=args.force
            )
            print(json.dumps(fit.to_dict(), indent=2))
            raise SystemExit(0 if fit.status in ("fitted", "cached") else 1)
        if args.prevent_cmd == "hub-status":
            print(json.dumps(get_hub().status(), indent=2))
            raise SystemExit(0)
        if args.prevent_cmd == "hub-fit":
            hub = get_hub()
            results = hub.fit_all(
                args.models,
                device=args.device,
                steps=args.steps,
                force=args.force,
                parallel=bool(args.parallel),
                max_workers=int(args.max_workers),
            )
            print(json.dumps({"shipping_claim": False, "results": results}, indent=2))
            raise SystemExit(0)
        if args.prevent_cmd == "unlock-g4":
            from core.prevention.generate_prevented import ensure_correct_shipping_from_sheet
            from core.prevention.claim_sheet import load_claim_sheet

            out = ensure_correct_shipping_from_sheet()
            sheet = load_claim_sheet()
            print(
                json.dumps(
                    {
                        **out,
                        "correct_shipping": sheet.correct_shipping,
                        "user_visible_correct": sheet.user_visible_correct,
                        "deltaw_tnnls_ready": sheet.deltaw_tnnls_ready,
                    },
                    indent=2,
                )
            )
            raise SystemExit(0 if sheet.correct_shipping else 1)
        if args.prevent_cmd == "generate":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from core.prevention.generate_prevented import generate_prevented
            from core.extractor import ActivationExtractor

            evid = list(args.evidence or [])
            if args.evidence_file:
                evid.extend(Path(args.evidence_file).read_text(encoding="utf-8").splitlines())
            device = args.device
            if device.startswith("cuda") and not torch.cuda.is_available():
                device = "cpu"
            tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True).to(device)
            model.eval()
            try:
                extractor = ActivationExtractor(args.model)
            except Exception:
                extractor = None
            out = generate_prevented(
                model=model,
                tokenizer=tok,
                prompt=args.prompt,
                evidence=evid,
                model_id=args.model,
                device=device,
                max_new_tokens=args.max_new_tokens,
                pack_id=args.pack,
                allowlist=list(args.allow or []),
                mode=args.mode,
                extractor=extractor,
            )
            print(json.dumps(out, indent=2, default=str))
            raise SystemExit(1 if out.get("abstain") else 0)
        raise SystemExit(f"unknown prevent cmd: {args.prevent_cmd}")


if __name__ == "__main__":
    main()
