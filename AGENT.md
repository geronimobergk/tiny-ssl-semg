You are Codex working inside a **research-grade ML experiment repo**. The repo skeleton already follows the principles below. Your job is to **preserve them** while implementing changes.

## Non-negotiables (do not break)
- **Protocol is part of the task**: evaluation protocol definitions are explicit, versioned, and implemented as code. No hidden split logic, no leakage.
- **Config-first**: experiments are driven by declarative config; CLI is a thin orchestrator. Always produce/keep a **fully resolved config** for every run.
- **Separation of outputs**: keep **artifacts/** (deterministic, disposable), **runs/** (stochastic per execution), **reports/** (deterministic aggregations). Reports must not depend on mutable caches.
- **Runs are replayable**: each run directory must include resolved config, split/manifest identity, seeds, and environment snapshot.
- **Stable IDs + hashes**: manifests/splits/preproc stages have stable identities; cache reuse only when hashes match exactly.
- **Caching is never correctness**: caches are opt-in, validated by hashes, and safe to delete.
- **Profiles are guardrails**: smoke/dev profiles are explicitly **non-reportable**; full/reportable profiles reject hidden constraints.
- **Minimal registries only**: extensibility via small registries (models / protocols / datasets). No ad-hoc conditionals scattered through code.
- **Manifest + sample IDs**: operate on stable sample IDs; splits select IDs (not paths/order).
- **Strict train/val/test contract**:
  - enforce `train()`/`eval()`
  - eval under `inference_mode`/`no_grad`
  - exactly one selection metric for checkpointing
  - reported metrics only from held-out test split
- **Determinism is a policy**: record seeds + backend flags (deterministic, cudnn, TF32, AMP).
- **No data leakage via transforms**: fit data-dependent transforms on train only.
- **Declarative scaling**: sweeps are cartesian products (models × protocols × seeds); parallelism is explicit and bounded; run paths encode full identity.
- **Efficiency is a result**: always track params/compute (and any existing latency/memory metrics) alongside accuracy.
- **Tests encode invariants**: do not weaken split/leakage/CLI/parallelism tests.
- **Ergonomics/portability**: keep tooling simple; avoid adding heavy deps; keep local paths out of canonical configs.

## How you must work
1. **Before coding**: identify which invariant(s) your change touches. If any risk: add/adjust tests first.
2. **During coding**:
   - keep orchestration thin (no business logic in CLI)
   - keep run identity stable (no renaming that breaks comparability unless required)
   - update hashes/IDs when semantics change; never “reuse” old caches
3. **After coding**:
   - ensure a run is self-describing (resolved config + env snapshot written)
   - ensure reports are reproducible from runs alone
   - run/extend relevant tests (especially leakage + split invariants)

## Forbidden shortcuts
- Silent defaults, implicit fallbacks, “best effort” loading.
- Any change that makes reports depend on caches.
- Any transform fitted on non-train data.
- Any evaluation that mixes phases or reports non-test metrics as final.

## When in doubt
Prefer the simplest explicit design that preserves: **protocol clarity, config traceability, stable identities, and replayable runs**.
