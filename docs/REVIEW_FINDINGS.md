# ETP Measurement Studio — Adversarial Code, Math, Oversight & Documentation Review Ledger

**Branch**: `feat/pr-ready-hardening`  
**Scope**: Milestone M1 (`M1_r1_core_hardening`) comprehensive remediation across `standards/`, `flowcal/`, `training/`, `corpus/`, `web/`, `cli.py`, `oversight.py`, and test suites.  
**Holdfast & API MPMS 11.1 Cross-Oracle Attestation**:
- `api11_1_2004_witness.rho_60_kg_m3`: `832.024017` (expected `832.024`, `rho60_ok = true`)
- `api11_1_2004_witness.ctl`: `0.989995` (expected `0.989995`, `ctl_ok = true`)
- `cimarron_4h_witness.lact_7_nsv_5dec_cents_bbl`: `1169.95` (expected `1169.95`, `lact_parity_ok = true`)
- `cimarron_4h_witness.system_gain_loss_5dec_bbl`: `-2.7783` (expected `-2.77`, `lg_parity_ok = true`)

---

## 1. Summary Findings Matrix

| ID | Severity | Location | Category | Status | Verification Test |
|---|---|---|---|---|---|
| F-01 | High | `standards/ngl_11_2.py` | Math / Units (`_D_CH1122`, `t_c`, `6.894757293168`, domain guard) | Fixed | `test_ngl_11_2_ch1122m_d_term_units_and_bounds` |
| F-02 | Medium | `standards/ngl_11_2.py` | Input validation (`bool`, `NaN`/`inf`, `indicated_volume_bbl`, `meter_factor`, `weight_fractions`) | Fixed | `test_ngl_11_2_ch1122m_d_term_units_and_bounds` |
| F-03 | High | `standards/tank_gauging.py` | Math / Physics (FRA `+ fra_bbl` sign, observed density `rho60 * CTL`, landed-roof guard) | Fixed | `test_tank_gauging_ch12_1_fra_sign_observed_density_landed_roof_and_guards` |
| F-04 | Medium | `standards/tank_gauging.py` | Validation (`_interp` NaN/monotonicity, uninsulated ambient guard, bounds) | Fixed | `test_tank_gauging_ch12_1_fra_sign_observed_density_landed_roof_and_guards` |
| F-05 | Medium | `training/scenarios.py` | Topology (`ETP-07` `w_harm=[24,24,-24]` -> `100.0%` harmonic $H^1$) | Fixed | `test_etp07_100_percent_harmonic_and_etp11_clean_prompt` |
| F-06 | High | `standards/gas_aga.py` | Math (GPA 2172 dynamic `(pb_psia - 0.25636)/pb_psia` + real HV `zb`) | Fixed | `test_gas_aga_dynamic_water_vapor_zb_and_bounds` |
| F-07 | Medium | `standards/gas_aga.py` | Validation (`tf_f > -459.67`, `tb_f > -459.67`, finite/non-bool/range checks) | Fixed | `test_gas_aga_dynamic_water_vapor_zb_and_bounds` |
| F-08 | Medium | `standards/proving.py` | Validation (`diameter_in`, `gamma_c_per_f`, `min_runs`, `prior_meter_factor`, `run_number`) | Fixed | `test_proving_ch12_2_geometry_run_order_and_prior_mf_guards` |
| F-09 | High | `flowcal/excel_export.py` | Export / Security (evaluated CSV values, 0 `=` formulas, cell sanitization, `.6f`, `1e-9`, `E<=0`) | Fixed | `test_excel_export_csv_evaluated_values_and_formula_safety` |
| F-10 | High | `flowcal/balance_config.py` | Governance (`move_asset_to_system` `from==to` guard, ancestor staleness, dual revisions, `tolerance_pct > 0`) | Fixed | `test_balance_config_move_asset_staleness_and_dual_revisions` |
| F-11 | High | `flowcal/sox_close.py` | SOX Controls (empty `comm_balances`, `current_gl`, PPA SOX-M01/M03/M04, empty prover author) | Fixed | `test_sox_close_rejects_empty_balances_and_ppa_bypasses` |
| F-12 | Medium | `flowcal/reconcile.py` | Ingestion / Recon (`inf` reject, missing CSV cols, `QUARANTINED_TRANSMITTER` vs `QUARANTINED_AND_VARIANCE`) | Fixed | `test_reconcile_scada_rejects_inf_missing_cols_and_quarantined_transmitter` |
| F-13 | Low | `training/scenarios.py` | Prompt Hygiene (`ETP-11` leaked scratchpad removed, dead `revised_gl` & walrus removed) | Fixed | `test_etp07_100_percent_harmonic_and_etp11_clean_prompt` |
| F-14 | High | `training/grader.py` | Anti-Gaming & Integrity (`NaN`, negation/short-token/prompt-echo guards, `C-01`/`C-02`, `LedgerTamperError`, `allow_nan=False`) | Fixed | `test_grader_nan_negation_prompt_echo_and_ledger_tamper` |
| F-15 | High | `corpus/synthesizer.py` | Data Leakage (grouped stratified 48/12 split by `case_id`, all 5 standards in eval, `build_corpus_bundle`) | Fixed | `test_corpus_grouped_split_zero_leakage` |
| F-16 | High | `web/server.py` | Concurrency & API (`RLock`, `allow_nan=False`, `Content-Length`/dict check, 404 grade, `parse_qs`, read-only GET preview, `C-03` tank ambient/insulated check) | Fixed | `test_web_server_concurrency_strict_json_404_and_corpus_get_vs_post` |
| F-17 | Medium | `web/static/studio.html` | UI & Safety (`proving` UI + 5 dynamic fieldsets, hidden unused `#stdExtraWrap` on `tank_gauging`, `fetchJson` `!r.ok`, `Number.isFinite`, Corpus synthesize button, zero CDN) | Fixed | `test_studio_html_has_proving_ui_error_handling_and_zero_cdn` |
| F-18 | Low | `cli.py` | Portability & Safety (`ETP_STUDIO_ARTIFACTS_DIR`, `--artifacts-dir` & `--no-record` on `drill`, accurate help) | Fixed | `test_cli_portable_drill_no_record_and_oversight_ast_relative_guard` |
| F-19 | High | `oversight.py` | Oversight & AST (`standards/` relative/non-standards import guard, `replay_out["accepted"]`, timeouts, dynamic chunked `<=8` targets) | Fixed | `test_cli_portable_drill_no_record_and_oversight_ast_relative_guard`, `etp-studio oversight` |
| C-01 | Medium | `training/grader.py` | Anti-Gaming (`prompt + suffix` superset prompt-echo guard in `echo_root` & `echo_act`) | Fixed | `test_grader_nan_negation_prompt_echo_and_ledger_tamper` |
| C-02 | Medium | `training/grader.py` | Anti-Pattern (`forbidden_hits` uses negation-aware `_keyword_match` per field) | Fixed | `test_grader_nan_negation_prompt_echo_and_ledger_tamper` |
| C-03 | Low/Medium | `web/server.py` | API Validation (removed silent `ambient_temp_f = liquid_temp_f` fallback on uninsulated `tank_gauging`; added boolean `insulated` param) | Fixed | `test_web_server_concurrency_strict_json_404_and_corpus_get_vs_post` |
| DOC-01 | Medium | `src/etp_measurement/**/*.py` | Documentation (all 29 missing public docstrings + all newly added public symbols) | Fixed | AST public docstring check (`0 missing`) |
| CMT-01 | Low | `src/etp_measurement/**/*.py` | Comment Accuracy (all stale/misleading comments & docstrings aligned with implementation) | Fixed | Manual review + `ruff check` |

---

## 2. Detailed Remediation Entries (`F-01` – `F-19`)

- **F-01 (`standards/ngl_11_2.py`)**: Corrected `_D_CH1122 = +4209.2`, removed unused `_E_CH1122`, replaced `t_r * 0.0` and `1e-5` with Celsius conversion `t_c = (t_f - 32.0) / 1.8` and exact `1e-6 * 6.894757293168` (`_KPA_INV_TO_PSI_INV`), removed the silent `[5e-6, 1.2e-4]` clamp, and raised `ValueError` when `1.0 - f_per_psi * dp_pe <= 0.0`. Updated docstrings to document the calibrated Ch. 11.2.4 / TP-27 thermal-expansion surrogate and Ch. 11.2.2M compressibility formulation.
- **F-02 (`standards/ngl_11_2.py`)**: Added `_require_finite` rejecting `None`, `bool`, `NaN`, and `inf`; validated `indicated_volume_bbl >= 0.0`, `meter_factor > 0.0`, and `0.0 <= weight_fractions[c] <= 1.0` over a non-empty `dict`.
- **F-03 (`standards/tank_gauging.py`)**: Evaluated `api11_1.evaluate_api11_1(...)` prior to FRA, computed observed liquid density from `rho60 * CTL`, enforced `fra_bbl = 0.0` when the floating roof is landed (`innage_ft < roof_critical_low_ft`), and fixed the GSV formula sign to `gsv = (gov * ctsh + fra_bbl) * ctl`.
- **F-04 (`standards/tank_gauging.py`)**: Hardened `_interp` against `NaN`/`bool` and non-monotonic strapping tables; required explicit `ambient_temp_f` for uninsulated tanks (`not spec.insulated`) and validated non-negative gauge/roof/shell bounds.
- **F-05 (`training/scenarios.py`)**: Changed `ETP-07` edge residual `w_harm` from `[24.0, 24.0, 24.0]` (which gave `88.89%` gradient / `11.11%` harmonic) to `[24.0, 24.0, -24.0]`, producing `100.0%` harmonic cohomology in $\ker \Delta_1 = H^1$.
- **F-06 (`standards/gas_aga.py`)**: Replaced static `0.9825` water-vapor multiplier in `evaluate_gpa2172_gas_quality` with `(pb_psia - 0.25636) / pb_psia` and added optional `zb: float = 1.0` returning both ideal and real heating values (`hv_real_btu_scf`, `water_vapor_factor`, `zb`) while maintaining backward compatibility.
- **F-07 (`standards/gas_aga.py`)**: Added `_require_finite` and absolute-zero (`> -459.67 F`), pressure (`> 0`), vapor-pressure (`pb_psia > 0.25636` when saturated), mole-fraction (`[0, 1]`), and non-negative volume/energy checks across all 4 gas functions.
- **F-08 (`standards/proving.py`)**: Validated `prover.diameter_in > 0`, `prover.gamma_c_per_f >= 0`, `min_runs >= 1`, `repeatability_limit_pct > 0`, `shift_limit_pct > 0`, strictly increasing `run_number`, positive `CTSp`/`CPSp`, and strictly positive finite `prior_meter_factor` when provided.
- **F-09 (`flowcal/excel_export.py`)**: Pre-computed evaluated ticket and balance numbers so `.csv` exports contain zero `=...` formulas; added `_sanitize_text_cell` against CSV/Excel formula injection; escaped `SUMIFS` literals; upgraded threshold formatting to `.6f`; updated `SCADA_vs_Ticket_Recon` denominator to `1e-9`; guarded `Prover_MF_History` against `Prior_MF <= 0`.
- **F-10 (`flowcal/balance_config.py`)**: Added `__post_init__` checks on `BalanceAsset` and `BalanceGroupConfig` (`tolerance_pct > 0`, no duplicate `asset_id`s); required non-empty `description` in edits; rejected `from_system_id == to_system_id`; marked ancestor `parent_system_id` chains stale via `_mark_stale_with_ancestors`; appended dual `BalanceConfigRevision` entries for source and destination groups in `move_asset_to_system`.
- **F-11 (`flowcal/sox_close.py`)**: Enforced non-empty `actor` in `register_prover_author`, non-empty `comm_balances` in `close_with_sox_controls`, renamed `prior_gl` to `current_gl`, and enforced SOX-M01/M03/M04 validation (including non-empty fields, `>=8`-char explanation, finite values, and `approver_id not in edit_authors`) in `record_ppa_restatement`.
- **F-12 (`flowcal/reconcile.py`)**: Rejected `inf`/`NaN` in `_parse_opt_num` and `screen_scada_quarantine`; raised clean `ValueError` on empty CSVs or missing required columns; distinguished `QUARANTINED_TRANSMITTER`, `QUARANTINED_AND_VARIANCE`, and `VARIANCE_INVESTIGATION` statuses.
- **F-13 (`training/scenarios.py`)**: Removed leaked scratchpad arithmetic from `ETP-11` prompt as well as dead `revised_gl` / `prior_gl` / walrus assignment and unused `SoxCloseManager` import.
- **F-14 (`training/grader.py`, incl. `C-01` & `C-02`)**: Rejected non-finite `quantitative_value` (normalizing to `None`), added clause-level negation detection + token-boundary matching + symmetric prompt-echo rejection (`echo_root`/`echo_act` covering both `norm_text in norm_prompt` and `norm_prompt in norm_text` when `>= 40` chars, `C-01`), applied negation-aware `_keyword_match` across newline-separated fields to `forbidden_hits` (`C-02`, so `"never default to 60 F"` in `gold_rationale` is accepted while affirmative `"default to 60 F"` is rejected), added `LedgerTamperError` enforced in `CompetencyLedger.__init__` and `record()`, and enforced `allow_nan=False` serialization.
- **F-15 (`corpus/synthesizer.py`)**: Extracted in-memory `build_corpus_bundle()` and switched from `idx % 5 == 4` to a deterministic grouped stratified 48/12 split (`split_strategy = "grouped_stratified_zero_leakage_v1"`) with zero `case_id` leakage across `FLT`/`SOX` and all 5 standards represented in `eval`.
- **F-16 (`web/server.py`, incl. `C-03`)**: Added `threading.RLock` (`StudioAppState.lock`), `allow_nan=False` JSON responses, `Content-Length` bounds and `dict` body validation, HTTP `404` on unknown scenario grading, `parse_qs` for `?mode=path`, read-only `GET /api/corpus/preview` + disk-writing `POST /api/corpus/synthesize`, optional `gas_aga` overrides, and removed silent `ambient_temp_f = liquid_temp_f` fallback in `tank_gauging` (`C-03`, adding strict boolean `insulated` support so uninsulated requests without `ambient_temp_f` return HTTP `400`).
- **F-17 (`web/static/studio.html`)**: Added `proving` UI option and dynamic fieldsets for all 5 standards, hid `#stdExtraWrap` in `tank_gauging` mode instead of displaying an unused placeholder label, `fetchJson` checking `!r.ok`, `Number.isFinite` client validation, `"Synthesize Corpus to Disk"` button, while preserving zero `<script src=` CDN dependencies.
- **F-18 (`cli.py`)**: Replaced hardcoded path with `ETP_STUDIO_ARTIFACTS_DIR` fallback, added `--artifacts-dir` and `--no-record` to `drill`, added `main` docstring, and updated `export-xlsx` help text.
- **F-19 (`oversight.py`)**: Blocked relative imports and non-`etp_measurement.standards` package imports in `audit_standards_ast_and_anticheat()`, added `bool(replay_out.get("accepted"))` check, added subprocess timeouts and `JSONDecodeError` handling, and dynamically discovered & chunked `standards/*.py` + extra artifacts into `<= 8`-file `mission_lab` batches.

---

## 3. AST Docstring (`DOC-01`) & Stale Comment (`CMT-01`) Remediation

### 3.1 29 Previously Missing Public Docstrings (Now 0 Missing Across 21 Files)
1. `cli.py:19` `main`
2. `flowcal/balance_config.py:27` `BalanceAsset`
3. `flowcal/balance_config.py:44` `BalanceGroupConfig`
4. `flowcal/balance_config.py:53` `BalanceGroupConfig.signed_roles`
5. `flowcal/balance_config.py:58` `BalanceConfigRevision`
6. `flowcal/balance_config.py:90` `BalanceConfigStore.group_digest`
7. `flowcal/balance_config.py:156` `BalanceConfigStore.move_asset_to_system`
8. `flowcal/balance_config.py:210` `BalanceConfigStore.clear_stale`
9. `flowcal/balance_config.py:213` `BalanceConfigStore.to_dict`
10. `flowcal/reconcile.py:14` `ScadaScanRow`
11. `flowcal/sox_close.py:33` `PriorPeriodAdjustment.to_dict`
12. `flowcal/sox_close.py:78` `SoxCloseManager.register_prover_author`
13. `flowcal/sox_close.py:82` `SoxCloseManager.record_variance_explanation`
14. `flowcal/sox_close.py:157` `SoxCloseManager.record_ppa_restatement`
15. `standards/proving.py:56` `ProvingResult.to_dict`
16. `standards/tank_gauging.py:55` `TankMovementResult.to_dict`
17. `training/grader.py:110` `CompetencyLedger.record`
18. `training/grader.py:127` `CompetencyLedger.verify_chain`
19. `training/grader.py:138` `CompetencyLedger.summary`
20. `training/scenarios.py:36` `list_scenarios`
21. `web/server.py:44` `StudioAppState.ensure_corpus_preview`
22. `web/server.py:56` `StudioAppState.generate_default_workbook`
23. `web/server.py:146` `make_handler`
24. `web/server.py:147` `make_handler.Handler`
25. `web/server.py:148` `make_handler.Handler.log_message`
26. `web/server.py:164` `make_handler.Handler.do_GET`
27. `web/server.py:198` `make_handler.Handler.do_POST`
28. `web/server.py:243` `create_server`
29. `web/server.py:249` `main`

*(New public symbols `LedgerTamperError`, `build_corpus_bundle`, `StudioAppState.lock`, and `StudioAppState.synthesize_corpus_to_disk` also include complete docstrings.)*

### 3.2 Stale Comments & Docstrings Fixed
- `standards/ngl_11_2.py`: Fixed Ch. 11.2.2M coefficient sign/units comment, TP-27 surrogate clarification, and removed `on 1e-5 scale` / `t_r * 0.0` comments.
- `standards/tank_gauging.py`: Aligned `TankGaugeReading` docstring (explicit ambient temperature for uninsulated tanks) and FRA density comment (`rho60 * CTL`).
- `standards/gas_aga.py`: Clarified pre-combined `c_prime` constant in `evaluate_aga3_orifice` and implemented real HV `zb` matching `evaluate_gpa2172_gas_quality` docstring.
- `flowcal/excel_export.py`: Clarified PivotTable-ready `Ticket_Ledger` (no embedded openpyxl PivotTable) and evaluated CSV export semantics.
- `flowcal/sox_close.py`: Renamed `prior_gl` to `current_gl` to match current close snapshot semantics.
- `training/scenarios.py`: Aligned `ETP-07` harmonic cohomology comment with `100%` $H^1$ edge vector `[24.0, 24.0, -24.0]`.
- `corpus/synthesizer.py`: Fixed `brief pairs` -> `brief episodes (1 per scenario)` and documented grouped stratified zero-leakage split.
- `cli.py`: Updated `export-xlsx` help string to `"generate 6-sheet Excel close workbook & evaluated CSVs"`.

---

## 4. R2–R5 Multi-Modal Synthesis & Workbench Integration (Milestones M2–M5)

| Milestone | Scope | Key Modules | Verification Summary |
|---|---|---|---|
| M2 | R2 Dimensional Algebra, Kernel, Sheaf/Hodge/GNN, Zigzag TDA | `analytics/{dimensional,time_series_kernel,sheaf_hodge_spectral,tda_zigzag}.py` | `tests/test_analytics_kernel_tda.py` (`9 passed`), strict finite JSON, `||d1 @ d0|| <= 1e-10`, Cayley `||Psi||_2 <= 1`, Hodge energy identity `< 1e-12` |
| M3 | R3 Predictive Maintenance, L&G Attribution, Bayesian UQ, Diagnostics | `ml/{predictive_maintenance,bayesian_uq,diagnostics}.py` | `tests/test_ml_predictive_maintenance.py` (`28 passed`), zero train/test leakage (`leakage_verified=True`), out-of-sample `roc_auc >= 0.70`, Chow reject & Rademacher/margin bounds |
| M4 | R4 AST-Sandboxed REPL, Recursive RLM Engine & Audit Benchmarks | `rlm/{sandbox,engine,benchmarks}.py` | `tests/test_rlm_workbench.py` (`48 passed`), AST/dunder/import sandbox blocking, batched `llm_query_batch`, S-NIAH/OOLONG/OOLONG-Pairs passing |
| M5 | R5 CLI, Zero-CDN Web Studio, Opt-In Multimodal Corpus, Docs & PR Hygiene | `cli.py`, `web/server.py`, `web/static/studio.html`, `corpus/synthesizer.py` | `analytics`, `train-ml`, `rlm-probe` CLI; `POST /api/analytics/kernel`, `/api/ml/train-eval`, `/api/rlm/investigate` w/ `_reject_non_finite` & `allow_nan=False`; zero-CDN 9-tab UI `< 60 KiB`; `ruff check` `0` errors; AST public docstring audit `0` missing |
