# Changelog

Notable changes to SOLVAR are documented in this file. This release history compares the local `v0.2` demonstration build with the `v0.1.1` Public Beta currently published on GitHub.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow the identifiers displayed by the corresponding source builds.

## [v0.2] — 2026-11-28

### Added

- Added a PySide6 desktop presentation layer in `solvar_qt.py`, now used by the default launcher.
- Added a demonstration login screen with documented guest access and sign-out support.
- Added automatic synthetic-data fallback when the SQLite database is missing, unreadable, or empty, allowing the application to launch without patient data.
- Added a synthetic microbiology data generator covering approximately three years of background and baseline MDRO activity.
- Added a Developer Console, available from the dashboard or with **Ctrl+Shift+D**, with an activity log and controls for:
  - simulation dates and system-date reset;
  - acute outbreak injection by organism, ward, intensity, and duration;
  - gradually increasing outbreak surges;
  - mixed-ward multi-MDRO spikes involving CRE, MRSA, and VRE;
  - visual test alerts across severity levels;
  - baseline restoration; and
  - fresh synthetic-data generation.
- Added an Alert Inbox with active-signal counts, severity labels, probability and expected-case details, decision and outbreak thresholds, validation summaries, and navigation to the relevant organism analysis.
- Added a Facility Overview for cross-organism surveillance.
- Added tabbed organism workspaces: **Clinical Overview**, **Ward Intelligence**, and **Risk Modelling**.
- Added recent 28-day ward-burden rankings to complement the ward incidence heatmap.
- Added dedicated prospective outbreak-risk and expected-case charts.
- Added colonisation-pressure and exposed-ward visual context.
- Added summary KPI cards for incident cases, active alerts, next-period expected cases, and validation AUROC.
- Added selectable ward, lookback, daily/weekly/monthly aggregation, and multi-horizon early-warning controls to the redesigned interface.
- Added chart-specific explanatory tooltips for the additional surveillance and risk views.

### Changed

- Updated the release identifier to `v0.2`; the desktop interface displays **Build 1083**, replacing `v0.1.1` Public Beta Build 1041.
- Moved the default user experience from the original CustomTkinter dashboard to the new PySide6 interface while retaining the forecasting and analytics engine in the core module.
- Reorganised surveillance around organism selector cards, summary KPIs, application-level navigation, and focused analytical tabs.
- Redesigned alerts as a clinical-review workflow rather than only a compact sidebar notification list.
- Updated the visual theme, cards, navigation, dialog styling, loading states, and model-performance presentation.
- Refined prospective forecasting and walk-forward evaluation code for the demonstration workflow, including streamlined train-only decision-threshold selection.
- Historical-data period completeness is now assessed relative to the latest report date in the loaded dataset, supporting archived datasets and controlled demonstrations.
- Updated the dependency profile: added PySide6 and removed the requirement for statsmodels from this demonstration build.
- Updated the academic documentation to reference the accepted, citable Article in Press and DOI instead of describing the work as awaiting peer review.

### Removed

- Removed the interactive per-organism outbreak-configuration dialog from this streamlined demonstration build.
- Removed the sensitivity-analysis runner and its configuration interface, including threshold, decay, correlation, endemic–epidemic-bound, deduplication-window, and ensemble-ablation suites.
- Removed the integrated ARIMA, Poisson GLM, and naive-baseline evaluation pipelines from the demonstration build.
- Removed debug PDF report generation and its associated research-reporting views.
- Removed the separate ML-only comparison output from the prospective alert workflow; SOLVAR ensemble probabilities remain the basis of automated alerts.

> The removed benchmarking, sensitivity, ablation, and reporting utilities belong to the earlier research/reviewer-oriented snapshot. Their removal simplifies the public demonstration; it does not alter the methods or results reported in the associated article.

## [v0.1.1] — 2026-08-01

### Initial public beta

- Published the SOLVAR hybrid endemic–epidemic machine-learning framework.
- Supported CRE, ESBL-E, MRSA, MRAB, and VRE identification from routine microbiology records.
- Included seven-day incident-case deduplication, colonisation-pressure estimation, feature engineering, multi-step hurdle models, negative-binomial endemic–epidemic modelling, and adaptive three-expert ensembling.
- Included rolling-origin walk-forward validation, prospective probabilities for one to three periods ahead, expected-case forecasts, SHAP explanations, and severity-stratified alerts.
- Provided a CustomTkinter desktop dashboard with incidence forecasts, ward heatmaps, facility overview, model metrics, per-organism settings, sensitivity analyses, baseline comparisons, and debug reporting.
- Read the `patient_records` table from `~/Documents/hospital_data.db`, with support for a custom SQLite path through `launch_standalone()`.
