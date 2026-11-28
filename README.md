# ETP Measurement Studio (`etp-measurement-studio`)

Energy Transfer Partners **Sr. Analyst – Measurement (Req. 20150)** measurement analytics, training, FLOWCAL-class balance administration, predictive maintenance & UQ, RLM long-context auditing, and verified domain corpus synthesis workbench.

## Live Interactive Visual Workbench

- **Public GitHub Pages Dashboard**: https://zuluyokohama.github.io/etp-measurement-studio/ ([`docs/index.html`](docs/index.html) — zero-CDN interactive 5-tab visual workbench covering Standards Lab, Cimarron 4-H Sheaf/1-Hodge & GNN topology, Kernel/Zigzag TDA, SMOTE/Bayesian UQ + Chow reject curve, and RLM Audit + 12-Drill Matrix)
- **PR #1 Verification & Findings Ledger**: [`docs/REVIEW_FINDINGS.md`](docs/REVIEW_FINDINGS.md)

## Architecture Overview

- **`src/etp_measurement/standards/`** *(Pure Python 3.11+ stdlib + `sheaf_verify`/`hadukenn_core` only)*:
  - API MPMS 11.1, 11.2.2/11.2.4, 12.1/3, 12.2/4.8, AGA 3/7/8, GPA 2172, and Holdfast/v1.5.0 Cimarron 4-H cross-oracle parity (`rho60=832.024017`, `CTL=0.989995`, `LACT-7 NSV=1169.95 bbl`, `L&G=-2.7783 bbl`).
- **`src/etp_measurement/flowcal/`**:
  - Balance topology & dual-revision store (`balance_config.py`), SCADA quarantine & ticket reconciliation (`reconcile.py`), SOX M01–M04 close & PPA restatement (`sox_close.py`), and 6-sheet Excel + evaluated-value CSV export (`excel_export.py`).
- **`src/etp_measurement/analytics/`** *(R2)*:
  - Exact rational dimensional algebra (`dimensional.py`: `QFraction`, `SIUnit`), time-series kernel & endogenous scale/recurrence/HVG/Haar/Koopman Cayley-Padé operators (`time_series_kernel.py`), CSR sheaf resolvent, 1-Hodge, Ollivier-Ricci, spectral clustering, Diffusion Maps, and sheaf-neural GNN message passing (`sheaf_hodge_spectral.py`), and persistent/zigzag TDA over kNN-VR complexes (`tda_zigzag.py`).
- **`src/etp_measurement/ml/`** *(R3)*:
  - Leakage-free `imblearn` SMOTE pipelines (`predictive_maintenance.py`), conjugate/NB/MVN/GP/EM-MoE Bayesian UQ with Chow reject option (`bayesian_uq.py`), and Rademacher/Tikhonov/SVM-LOO/margin/BIC-AIC diagnostics (`diagnostics.py`).
- **`src/etp_measurement/rlm/`** *(R4)*:
  - AST-restricted external-context Python REPL (`sandbox.py`), recursive batched sub-call engine with `FINAL`/`FINAL_VAR` verification (`engine.py`), and S-NIAH/OOLONG/OOLONG-Pairs audit benchmarks (`benchmarks.py`).
- **`src/etp_measurement/training/`, `corpus/`, `oversight.py`, `cli.py`, `web/`** *(R1 & R5)*:
  - 12 fault-injection drills with tamper-evident SHA-256 `CompetencyLedger`, grouped-stratified corpus synthesis (`synthesize_corpus` 60 episodes `48/12` + opt-in `synthesize_multimodal_corpus`), AST & `mission-lab` DAG oversight, `etp-studio` CLI, and zero-CDN local Web Training Studio.

## CLI Usage (`etp-studio`)

```bash
.venv/bin/etp-studio parity
.venv/bin/etp-studio scenarios
.venv/bin/etp-studio drill ETP-01 --grade-reference
.venv/bin/etp-studio export-xlsx
.venv/bin/etp-studio synthesize-corpus
.venv/bin/etp-studio analytics --mode all --unit BBL --samples 128
.venv/bin/etp-studio train-ml --seed 42 --n-samples 400 --imbalance-ratio 0.12 --with-uq
.venv/bin/etp-studio rlm-probe
.venv/bin/etp-studio oversight
.venv/bin/etp-studio serve --host 127.0.0.1 --port 8780
```

## Web Training Studio API Routes (`src/etp_measurement/web/server.py`)

- `GET /`, `/studio.html` — Zero-CDN single-file workbench UI
- `GET /api/health`, `/api/scenarios`, `/api/scenarios/<case_id>`, `/api/balance/config`, `/api/scorecard`, `/api/corpus/preview`
- `POST /api/scenarios/<case_id>/grade`, `/api/standards/calculate`, `/api/balance/config`, `/api/corpus/synthesize`, `/api/export/xlsx`
- `POST /api/analytics/kernel` — Telemetry kernel, sheaf/Hodge/GNN, and zigzag TDA analysis
- `POST /api/ml/train-eval` — Imbalance-aware predictive maintenance, L&G attribution, and optional Bayesian UQ
- `POST /api/rlm/investigate` — AST-sandboxed external-REPL RLM audit probe

## Environment Configuration

All staged sibling repository and artifact paths default cleanly under `$HOME` and can be overridden via environment variables:

- `ETP_V150_SRC_DIR` — Path to `HaDukeNN_LLM-v1.5.0-liquid-measurement-scene/src`
- `ETP_HOLDFAST_DIR` — Path to `ZuluYokohama/holdfast` witness reference repository
- `ETP_MISSION_LAB_ROOT` — Path to `ZuluYokohama/mission-lab`
- `ETP_JOVIN_HARNESS_BIN` — Path to `jovin-harness` CLI executable
- `ETP_HOST_VENV_PYTHON` — Path to host Python interpreter with `mission-lab` dependencies
- `ETP_STUDIO_ARTIFACTS_DIR` — Output directory for generated `.xlsx`, CSV, corpus, and ledger artifacts

## Verification

```bash
.venv/bin/ruff check src tests
.venv/bin/pytest -v                      # Full 237-test unit + 5-tier E2E suite
.venv/bin/pytest --ignore=tests/e2e -v   # Fast 116-test unit/integration suite
.venv/bin/etp-studio parity
.venv/bin/etp-studio oversight
```

Integrates read-only with:
- `HaDukeNN_LLM-v1.5.0-liquid-measurement-scene` (`sheaf_verify.api11_1`, `liquid_adapter`, `liquid_scene_ops`, `hadukenn_core.liquid_engine_bridge`)
- `ZuluYokohama/holdfast` (Cimarron 4-H API MPMS 11.1 cross-oracle witness)
- `mission-lab`, `JoVin`, and `jovin-harness` via `liquid-oversight-v150`
