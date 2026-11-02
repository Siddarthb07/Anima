# GPU yield to Bumblebee

**2026-11-14:** Anima `run_deltaw_tnnls` / draft-push waiters **stopped**.

Only Bumblebee TAI (`scripts/tai/run_worker_job.py`) may use the GPU until the TAI sweep finishes.

Resume Anima with: `scripts/resume_draft_push_when_tai_clear.sh` (waits for TAI clear first).

Do not expand IEEE draft until `draft_ready=true` — see `DRAFT_HOLD.md`.
