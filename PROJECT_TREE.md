research-ml-experiment-skeleton/
├─ README.md
├─ LICENSE
├─ pyproject.toml                # installable package + pinned deps via uv lockfile
├─ uv.lock
├─ .gitignore
├─ Makefile                      # thin shortcuts (lint/test/run)
│
├─ configs/                      # config-first, layered, no silent defaults
│  ├─ base/
│  │  ├─ experiment.yaml         # canonical experiment (model, protocol, data, pipeline, metrics)
│  │  ├─ system.yaml             # canonical runtime policy (determinism, precision, logging)
│  │  └─ pipelines/              # pipeline definitions (kind + stages)
│  │     ├─ supervised.yaml
│  │     ├─ ssl_linear_probe.yaml
│  │     ├─ ssl_adapt.yaml
│  │     └─ supervised_compute_matched.yaml
│  ├─ profiles/
│  │  ├─ smoke.yaml              # non-reportable: tiny data, few steps
│  │  ├─ dev.yaml                # non-reportable: fast iterations
│  │  └─ full.yaml               # reportable: strict guardrails enabled
│  ├─ plans/
│  │  ├─ ablation_small.yaml     # cartesian product over factors (models×protocols×pipelines×seeds)
│  │  └─ sweep.yaml
│
├─ src/
│  └─ tiny_ssl_semg/                     # package name
│     ├─ __init__.py
│     │
│     ├─ cli/
│     │  ├─ __init__.py
│     │  └─ main.py              # single entrypoint: train / eval / report / plan
│     │
│     ├─ config/
│     │  ├─ __init__.py
│     │  ├─ schema.py            # typed schema + validation (no silent defaults)
│     │  ├─ load.py              # layering: base + profile + overrides => resolved config
│     │  └─ resolve.py           # fill derived fields, freeze, and emit resolved config
│     │
│     ├─ identity/
│     │  ├─ __init__.py
│     │  ├─ hashing.py           # stable hashes for manifests/splits/protocol instances
│     │  └─ ids.py               # stable sample_id derivation from semantic fields
│     │
│     ├─ data/
│     │  ├─ __init__.py
│     │  ├─ download.py          # NinaPro DB2 download helper
│     │  ├─ manifest.py          # build/read manifest; manifest is canonical "what exists"
│     │  ├─ io.py                # dataset readers (pure, auditable)
│     │  ├─ transforms.py        # split-safe transforms (fit on train/calibration only)
│     │  ├─ windowing.py         # deterministic window extraction + IDs + boundary discard
│     │  ├─ splits/
│     │  │  ├─ __init__.py
│     │  │  ├─ build.py          # build_splits(manifest, protocol) -> SplitBundle
│     │  │  ├─ types.py          # SplitBundle dataclass / typed structure
│     │  │  ├─ store.py          # read/write SplitBundle as artifact
│     │  │  └─ leakage_checks.py # hard invariants: no overlap, no leakage
│     │  └─ fixtures/            # tiny local fixture dataset for tests/smoke runs
│     │
│     ├─ protocols/              # evaluation protocol = part of the model
│     │  ├─ __init__.py
│     │  ├─ base.py              # Protocol interface: build() + fingerprint()
│     │  ├─ contract_tests.py    # shared assertions for protocol outputs
│     │  ├─ loso.py              # LOSO alias
│     │  ├─ loso_cross_subject.py
│     │  └─ subject_adaptation.py
│     │
│     ├─ models/
│     │  ├─ __init__.py
│     │  ├─ base.py              # Model interface (forward, loss hooks, etc.)
│     │  ├─ tiny_tcn.py
│     │  └─ cnn_baseline.py
│     │
│     ├─ ssl/
│     │  ├─ __init__.py
│     │  ├─ msm.py               # masking + loss
│     │  ├─ decoder.py           # lightweight recon head
│     │  └─ pretrain.py          # pretraining runner (encoder-only checkpoint)
│     │
│     ├─ training/
│     │  ├─ __init__.py
│     │  ├─ budget.py             # compute-matched budget accounting
│     │  ├─ loop.py              # strict train/eval contract
│     │  ├─ checkpointing.py     # checkpoint policy derived from config
│     │  ├─ metrics.py           # metric computation (test-only for reporting)
│     │  └─ reproducibility.py   # seeds, deterministic flags, backend settings recorded
│     │
│     ├─ efficiency/
│     │  ├─ __init__.py
│     │  ├─ stats.py             # params, MACs/sec, receptive field checks
│     │  └─ timing.py            # lightweight wall-time sampling
│     │
│     ├─ registry/
│     │  ├─ __init__.py
│     │  ├─ models.py            # minimal registries (explicit extension points)
│     │  ├─ protocols.py
│     │  └─ datasets.py
│     │
│     ├─ orchestration/
│     │  ├─ __init__.py
│     │  ├─ run_dir.py           # run identity => directory structure
│     │  ├─ artifacts.py         # cache policy + validation by hash
│     │  ├─ runner.py            # executes one run from resolved config
│     │  └─ plan.py              # expands declarative plans into run specs
│     │
│     ├─ reporting/
│     │  ├─ __init__.py
│     │  ├─ aggregate.py         # deterministic aggregation from runs/
│     │  ├─ tables.py            # produces CSV/LaTeX/Markdown tables
│     │  └─ plots.py             # plots from frozen run trees (no caches)
│     │
│     ├─ deploy/
│     │  ├─ __init__.py
│     │  ├─ onnx_export.py
│     │  └─ quant_int8.py
│     │
│     └─ utils/
│        ├─ __init__.py
│        ├─ logging.py
│        └─ typing.py
│
├─ scripts/
│  ├─ download.py                 # wrapper for tiny_ssl_semg.data.download
│  ├─ build_manifest.py           # calls tiny_ssl_semg.data.manifest
│  └─ reproduce_run.py            # "one-command replay" helper
│
├─ tests/                         # encode invariants, leakage checks, cli executability
│  ├─ conftest.py
│  ├─ test_config_resolves.py
│  ├─ test_split_no_leakage.py
│  ├─ test_run_is_self_describing.py
│  ├─ test_cli_smoke.py
│  ├─ test_timeblock_splits.py
│  ├─ test_split_local_normalization.py
│  ├─ test_ssl_scope.py
│  ├─ test_budget_accounting.py
│  └─ test_efficiency_invariants.py
│
├─ outputs/                       # NEVER commit; user-configurable root
│  ├─ artifacts/                  # disposable caches; validated by hashes
│  │  ├─ manifests/
│  │  ├─ preprocess/
│  │  └─ features/
│  ├─ runs/                       # stochastic per-execution outputs
│  │  └─ <run_id>/                # encodes full run identity
│  │     ├─ resolved_config.yaml
│  │     ├─ ids.json              # manifest_id, split_id, protocol_id, code_version
│  │     ├─ env.json              # pip freeze / device / precision / backend flags
│  │     ├─ metrics.jsonl         # stepwise metrics (append-only)
│  │     ├─ checkpoints/
│  │     └─ logs.txt
│  └─ reports/                    # deterministic aggregation only
│     ├─ report_config.yaml       # inputs: which runs, which selection rules
│     ├─ tables/
│     └─ figures/
│
└─ docs/
   ├─ DESIGN.md                   # principles + repo contracts (short, enforced by tests)
   ├─ PROTOCOLS.md                # protocol definitions + assumptions (versioned)
   └─ REPRODUCIBILITY.md           # determinism policy + how to replay
