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
│  │  ├─ experiment.yaml         # canonical experiment (model, protocol, data, train, metrics)
│  │  └─ system.yaml             # canonical runtime policy (determinism, precision, logging)
│  ├─ profiles/
│  │  ├─ smoke.yaml              # non-reportable: tiny data, few steps
│  │  ├─ dev.yaml                # non-reportable: fast iterations
│  │  └─ full.yaml               # reportable: strict guardrails enabled
│  ├─ plans/
│  │  ├─ ablation_small.yaml     # cartesian product over factors (models×protocols×seeds)
│  │  └─ sweep.yaml
│
├─ src/
│  └─ mlexp/                       # package name (rename)
│     ├─ __init__.py
│     │
│     ├─ cli/
│     │  ├─ __init__.py
│     │  └─ main.py              # single entrypoint: train / eval / report / plan (optional: overrides)
│     │
│     ├─ config/
│     │  ├─ __init__.py
│     │  ├─ schema.py            # typed schema + validation (no silent defaults)
│     │  ├─ load.py              # layering: base + profile + overrides (via cli) => resolved config
│     │  └─ resolve.py           # fill derived fields, freeze, and emit resolved.yaml
│     │
│     ├─ identity/
│     │  ├─ __init__.py
│     │  ├─ hashing.py           # stable hashes for manifests/splits/protocol instances
│     │  └─ ids.py               # stable sample_id derivation from semantic fields
│     │
│     ├─ data/
│     │  ├─ __init__.py
│     │  ├─ manifest.py          # build/read manifest; manifest is canonical "what exists"
│     │  ├─ io.py                # dataset readers (pure, auditable)
│     │  ├─ transforms.py        # split-safe transforms (fit on train only)
│     │  ├─ splits/
│     │  │  ├─ __init__.py
│     │  │  ├─ build.py          # build_splits(manifest, protocol_instance) -> SplitBundle
│     │  │  ├─ types.py          # SplitBundle dataclass / typed structure
│     │  │  ├─ store.py          # read/write SplitBundle as artifact
│     │  │  └─ leakage_checks.py # hard invariants: no overlap, no leakage
│     │  └─ fixtures/            # tiny local fixture dataset for tests/smoke runs
│     │
│     ├─ protocols/              # evaluation protocol = part of the model
│     │  ├─ __init__.py
│     │  ├─ base.py              # Protocol interface: build() + fingerprint()
│     │  ├─ contract_tests.py    # optional: shared assertions for protocol outputs
│     │  └─ loso.py              # example protocol instance logic
│     │
│     ├─ models/
│     │  ├─ __init__.py
│     │  ├─ base.py              # Model interface (forward, loss hooks, etc.)
│     │  ├─ tiny_tcn.py
│     │  └─ cnn_baseline.py
│     │
│     ├─ training/
│     │  ├─ __init__.py
│     │  ├─ loop.py              # strict train/eval contract, one selection metric
│     │  ├─ checkpointing.py      # checkpoint policy derived from config
│     │  ├─ metrics.py            # metric computation (test-only for reporting)
│     │  └─ reproducibility.py    # seeds, deterministic flags, backend settings recorded
│     │
│     ├─ efficiency/
│     │  ├─ __init__.py
│     │  ├─ stats.py              # params, MACs/FLOPs estimates, memory
│     │  └─ timing.py             # lightweight wall-time sampling
│     │
│     ├─ registry/
│     │  ├─ __init__.py
│     │  ├─ models.py             # minimal registries (explicit extension points)
│     │  ├─ protocols.py
│     │  └─ datasets.py
│     │
│     ├─ orchestration/
│     │  ├─ __init__.py
│     │  ├─ run_dir.py            # run identity => directory structure
│     │  ├─ artifacts.py          # cache policy + validation by hash
│     │  ├─ runner.py             # executes one run from resolved config
│     │  └─ plan.py               # expands declarative plans into run specs
│     │
│     ├─ reporting/
│     │  ├─ __init__.py
│     │  ├─ aggregate.py          # deterministic aggregation from runs/
│     │  ├─ tables.py             # produces CSV/LaTeX/Markdown tables
│     │  └─ plots.py              # plots from frozen run trees (no caches)
│     │
│     └─ utils/
│        ├─ __init__.py
│        ├─ logging.py
│        └─ typing.py
│
├─ scripts/
│  ├─ download_data.sh            # optional, explicit data acquisition
│  ├─ build_manifest.py           # calls rex.data.manifest
│  └─ reproduce_run.py            # “one-command replay” helper
│
├─ tests/                         # encode invariants, leakage checks, cli executability
│  ├─ test_config_resolves.py
│  ├─ test_split_no_leakage.py
│  ├─ test_run_is_self_describing.py
│  ├─ test_cli_smoke.py
│  └─ fixtures/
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
