# Guiding Principles for Research-Grade Deep Learning Experiments

This document defines a set of **design principles** for building **lean, reproducible, and scientifically rigorous deep learning experiment codebases**.
It is intended for **research-grade side projects, method studies, and portfolio demos**—where clarity, correctness, and comparability matter more than scale or feature completeness.

The principles focus on **making experimental intent explicit**, **preventing silent errors**, and **ensuring results remain interpretable and defensible**, without introducing unnecessary abstraction or tooling.

---

## 1) Treat the evaluation protocol as part of the model

**Principle**
The evaluation protocol is a *first-class experimental component*, on equal footing with the model architecture, loss, and optimizer.

**Rationale**
Different protocols measure fundamentally different capabilities (e.g., personalization vs. generalization). If a protocol can change model ranking, it is not “just evaluation”—it defines the task.

**Implications**

* Protocol definitions must be explicit, versioned, and reproducible.
* Protocol logic should be implemented as code (not implicit data handling).
* Protocol correctness (e.g., no leakage) is a hard invariant, not a convention.

---

## 2) Make the pipeline config-first, with explicit layering and guardrails

**Principle**
Experiments are driven by declarative configuration; the CLI is a thin orchestrator.

**Rationale**
Config-first design makes experiments reviewable, reproducible, and easy to vary without editing code. Layering enables safe adaptation to local constraints.

**Design**

* **Base config** defines the canonical experiment.
* **Profiles** apply constrained overlays (e.g., smoke, dev, full).
* **Overrides** allow via cli explicit, logged deviations.

**Invariant**

* No silent defaults: the resolved config must fully describe the run.

---

## 3) Separate *artifacts*, *runs*, and *reports*

**Principle**
Persist outputs into three distinct categories:

* **Artifacts:** deterministic, regenerable build products (cache-like).
* **Runs:** stochastic, per-execution outputs (checkpoints, metrics).
* **Reports:** deterministic aggregations derived from completed runs.

**Rationale**
This separation prevents accidental mixing of intermediate state with reportable results and enables deterministic reporting from a fixed run tree.

**Invariant**

* Artifacts are disposable.
* Reports must never depend on mutable caches.

---

## 4) Make every run self-describing and replayable

**Principle**
A run directory must explain *exactly* what happened—without relying on external state.

**Rationale**
Scientific comparability and debugging require that every run records its full experimental context.

**Each run records**

* Fully resolved configuration
* Dataset/split identity
* Random seed(s)
* Environment snapshot (library versions, device, precision)

---

## 5) Encode identity and comparability using stable IDs and hashes

**Principle**
All data-defining entities (manifests, splits, preprocessing stages) have **stable identities** derived from their semantic inputs.

**Rationale**
If inputs change, comparability must break loudly—not silently.

**Design**

* Sample identity is derived from semantic fields, not row order.
* Splits are hashed from:

  * manifest identity
  * protocol definition
  * protocol instance parameters

**Invariant**

* Cache reuse is allowed *only* when hashes match exactly.

---

## 6) Cache aggressively—but verify correctness and keep caches disposable

**Principle**
Caching is a performance optimization, never a correctness mechanism.

**Rationale**
Stale caches destroy reproducibility. A cache that cannot be validated must be treated as invalid.

**Design**

* Cache validity is verified via hashes of defining inputs.
* Caches are opt-in per stage.
* Cached outputs are safe to delete and regenerate.

---

## 7) Profiles are guardrails, not convenience defaults

**Principle**
Profiles exist to **prevent accidental misuse**, not to provide shortcuts.

**Rationale**
In research code, it is easy to accidentally report from a capped or fixture run. Profiles enforce intent by design.

**Design**

* Profiles explicitly label runs as *reportable* or *non-reportable*.
* Full/reportable profiles reject hidden constraints unless explicitly allowed.
* The active profile is always logged.

---

## 8) Keep extensibility explicit via minimal registries

**Principle**
Extension points are explicit and minimal: implement an interface, register it, reference it from config.

**Rationale**
This keeps orchestration stable and avoids conditional logic growth.

**Applies to**

* Models
* Evaluation protocols
* Datasets / split strategies

---

## 9) Represent data via a manifest; operate on stable sample IDs

**Principle**
The manifest is the canonical definition of *what exists*; all downstream logic operates on stable sample identifiers.

**Rationale**
This decouples data generation from data consumption and enables deterministic split validation.

**Invariant**

* Splits select sample IDs, never raw file paths or implicit ordering.

---

## 10) Define a strict train / validation / test contract

**Principle**
Training, validation, and testing semantics are explicit and non-negotiable.

**Rationale**
Most subtle research bugs arise from sloppy phase boundaries.

**Invariant**

* `train` and `eval` modes are strictly enforced.
* Evaluation runs under `inference_mode` / `no_grad`.
* Exactly **one** declared selection metric drives checkpointing.
* All reported metrics are computed only on the held-out test split.

---

## 11) Make determinism a documented policy, not an assumption

**Principle**
Reproducibility behavior is explicit, configurable, and recorded.

**Rationale**
Seeded does not mean deterministic in PyTorch; backend behavior must be acknowledged.

**Design**

* Record:

  * seed
  * deterministic algorithms flag
  * backend settings (e.g., cudnn benchmark, TF32)
  * precision / AMP mode
* Deterministic execution is optional but explicit.

**Invariant**

* Reproducibility claims match recorded settings.

---

## 12) Control data-dependent transforms to prevent leakage

**Principle**
Any data-dependent transformation is fit on training data only.

**Rationale**
Statistical leakage often bypasses split logic entirely.

**Applies to**

* Normalization
* Standardization
* PCA / learned projections

---

## 13) Scale experiments via declarative plans and explicit scheduling

**Principle**
The experiment workload is a declarative cartesian product over factors (e.g., models × protocols × seeds).

**Rationale**
This yields predictable run trees, safe parallelism, and simple aggregation.

**Design**

* Parallelism is explicit and bounded.
* Resource partitioning is deterministic.
* Run directory structure encodes full run identity.

---

## 14) Treat efficiency as a first-class experimental result

**Principle**
Accuracy alone is insufficient; efficiency is part of model identity.

**Rationale**
Practical deployment is constrained by compute, latency, and memory.

**Design**

* Record parameter counts and compute estimates per run.
* Provide lightweight tooling to estimate wall-time and capacity needs.
* Efficiency metrics are reported alongside performance.

---

## 15) Use tests to encode invariants and pipeline contracts

**Principle**
Critical assumptions are enforced by tests, not documentation.

**Rationale**
Leakage bugs and orchestration regressions are inevitable without enforcement.

**Test scope**

* Split invariants and leakage checks
* End-to-end CLI executability on fixture data
* Parallel execution safety

---

## 16) Optimize for contributor ergonomics and portability

**Principle**
Prefer simple, auditable tooling and keep local variability out of canonical configs.

**Rationale**
Low-friction onboarding and minimal dependencies are essential for reproducible research.

**Design**

* Single CLI entry point
* Installable package
* Environment and output paths configurable via config
* Minimal dependency surface

---

## Summary

These principles define a **lean but serious experiment harness**:

* **Scientifically defensible**
* **Reproducible by construction**
* **Explicit about intent and constraints**
* **Small enough to understand end-to-end**
