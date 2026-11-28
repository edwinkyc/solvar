# SOLVAR

**Stochastic Outbreak Learning and Variance-Aware Regression**

A hybrid endemic–epidemic machine-learning framework and desktop dashboard for prospective surveillance of healthcare-associated multidrug-resistant organisms (MDROs).

SOLVAR converts routine microbiology records into organism-specific incidence trends, expected-case forecasts, and calibrated probabilities of statistically high-incidence periods up to three weeks ahead. It is designed to support earlier infection prevention and control (IPC) review, ward prioritisation, and resource planning.

- **Current release:** `v0.2` 
- **Research article:** [npj Antimicrobials and Resistance — Article in Press](https://doi.org/10.1038/s44259-026-00300-w)  
- **License:** [GNU General Public License v3.0](LICENSE)

## Why SOLVAR?

Conventional surveillance is often retrospective, while purely data-driven forecasts may not reflect transmission dynamics. SOLVAR combines three complementary probabilistic experts:

1. **Direct ML expert** — predicts high-incidence-period probability from engineered epidemiological features.
2. **ML-informed endemic–epidemic expert** — combines an ML-derived endemic mean with an autoregressive epidemic component.
3. **Baseline endemic–epidemic expert** — uses a time-decay-weighted historical transmission estimate without engineered features.

A Hedge-style adaptive ensemble weights the experts separately by organism and forecast horizon using earlier walk-forward validation performance, with a Brier-score fallback when outcome history is limited. Probabilities are combined in logit space. Negative-binomial observation models explicitly account for overdispersion.

## Key capabilities

- **Five MDRO groups:** carbapenem-resistant Enterobacterales (CRE), extended-spectrum beta-lactamase-producing Enterobacterales (ESBL-E), methicillin-resistant *Staphylococcus aureus* (MRSA), multidrug-resistant *Acinetobacter baumannii* (MRAB), and vancomycin-resistant enterococci (VRE).
- **Prospective risk:** calibrated high-incidence-period probabilities for the next one to three periods, with expected-case estimates.
- **Temporal validation:** rolling-origin walk-forward evaluation with AUROC, AUPRC, F1, sensitivity, specificity, RMSE, and related metrics when sufficient history is available.
- **Explainable forecasts:** SHAP feature importance and concise alert explanations when SHAP is available; model-based importance fallback otherwise.
- **Surveillance workspace:** incidence trends, moving averages, Bollinger Bands, ML-only and SOLVAR forecasts, and incomplete-period indicators.
- **Ward intelligence:** ward incidence heatmaps and recent ward-burden rankings.
- **Risk modelling views:** outbreak probabilities, expected cases, colonisation pressure, and exposed-ward context.
- **Facility overview and Alert Inbox:** cross-organism monitoring, severity-stratified signals, supporting forecast details, and direct navigation to organism analysis.
- **Flexible analysis scope:** ward and lookback filters, daily/weekly/monthly aggregation, and optional multi-horizon early warning.
- **Self-contained demonstration:** synthetic data generation, selectable simulation dates, configurable outbreak scenarios, and visual test alerts.

## Quick start

### Requirements

- Python 3.10 or later
- Tkinter support supplied by your Python installation
- The Python packages listed below

```bash
python -m pip install pandas numpy scipy matplotlib customtkinter PySide6 scikit-learn xgboost shap
```

`scikit-learn` is required for the ML pipeline. XGBoost is the primary estimator when installed, with scikit-learn fallbacks for supported steps. SHAP is optional: the application still runs without it, but SHAP explanations are disabled.

### Launch

Keep `solvar.py` and `solvar_qt.py` in the same directory, then run:

```bash
python solvar.py
```

The default desktop interface is implemented in PySide6. At the demonstration login, use:

- **Username:** `guest`
- **Password:** `1234`

These credentials provide demonstration access only; they are not an authentication or access-control mechanism for clinical deployment.

### Try it without a database

If the default database is absent, unreadable, or contains no records, SOLVAR automatically generates approximately three years of synthetic microbiology data. No real patient data are required for demonstration mode.

Open the **Developer Console** from the dashboard or press **Ctrl+Shift+D** to:

- generate a fresh synthetic baseline;
- set a simulation date or return to the system date;
- inject an acute outbreak or gradually increasing surge;
- create a mixed-ward, multi-MDRO spike;
- fire visual test alerts; and
- reset the working dataset to its baseline.

Scenario injection operates on an in-memory working copy. It does not rewrite the source SQLite database.

## Using your own microbiology data

SOLVAR reads a local SQLite database:

| Setting | Value |
|---|---|
| Default database path | `~/Documents/hospital_data.db` |
| Required table | `patient_records` |
| Custom path | Pass a SQLite path to `launch_standalone(db_path=...)` |

For example:

```python
from solvar import launch_standalone

launch_standalone("/path/to/your/hospital_data.db")
```

### Input schema

Column names are case-sensitive unless your database driver normalises them.

| Column | Requirement | Purpose |
|---|---|---|
| `RptReadyDate` | Required | Final microbiology report date; parsed as a datetime. Invalid or missing dates are excluded. |
| `Organism` | Required | Organism name used for rule-based MDRO classification. |
| `PatientKey` or `HN` | Required in practice | Stable patient identifier for incident-episode deduplication and colonisation-pressure estimation. `PatientKey` takes precedence when both are present. |
| `Ward` | Recommended | Ward filtering, heatmaps, burden rankings, and exposed-ward counts. |
| Antimicrobial susceptibility columns | Required for phenotype-based classification | Columns containing `S`, `I`, or `R` values are detected automatically. Drug names or standard abbreviations may be used, such as `MEM`, `VAN`, `OXA`, `CTX`, or `Imipenem`. |
| `ESBL` | Optional | A value of `+` can identify ESBL-producing isolates in addition to resistance-based rules. |
| `Age`, `Sex`, `Specialty`, `LOS` | Optional | Demographic and stay-related context used by the processing pipeline. |
| `Bed` | Optional | Retained during case identification for compatible data workflows. |

Use de-identified data appropriate for your governance environment. The study dataset is not included in this repository.

### Default case definitions

| MDRO | Organism and resistance logic |
|---|---|
| **CRE** | Included Enterobacterales resistant to imipenem, meropenem, ertapenem, or doripenem. |
| **ESBL-E** | Included Enterobacterales resistant to cefotaxime, ceftazidime, cefepime, or ceftriaxone, or carrying an `ESBL` value of `+`. |
| **MRSA** | *Staphylococcus aureus* resistant to oxacillin, cefoxitin, or methicillin. |
| **MRAB** | *A. baumannii* or *A. calcoaceticus–baumannii* complex with resistance to at least three drugs from the predefined panel. |
| **VRE** | *Enterococcus faecalis* or *E. faecium* resistant to vancomycin. |

Repeated positive cultures are deduplicated within a seven-day window for the same patient and MDRO. Colonisation pressure is estimated from unique patients with positive cultures in a trailing seven-day window.

## Understanding the output

- **Expected cases** estimate future incident-episode counts; they are not a substitute for probability-based risk assessment.
- **Outbreak probability** refers to exceeding a dynamically calibrated statistical threshold, not a clinically declared or laboratory-confirmed outbreak.
- **Decision threshold** is selected from training-fold results and is used to convert probability estimates into alert signals.
- **Walk-forward metrics** describe retrospective temporal validation on the loaded data. They may be unavailable or imprecise when high-incidence events are rare.
- **SHAP explanations** identify influential model features; they do not establish causation.

Weekly aggregation is the configuration evaluated in the associated study. Daily and monthly views are available for exploration, but their operating characteristics should be validated locally before operational use.

## Research summary

The associated retrospective study analysed **44,386 incident MDRO episodes from 19,155 patients** in a 1,700-bed hospital during 2021–2026. Models were assessed using rolling-origin walk-forward validation over 96 weekly periods.

For one-week-ahead CRE classification, SOLVAR reported an AUROC of **0.885** (95% CI 0.803–0.955), sensitivity of **0.769**, specificity of **0.829**, and negative predictive value of **0.906**. Multi-horizon CRE AUROC reached **0.955** at three weeks ahead. These are study-specific retrospective results, not performance guarantees for other settings.

## Limitations and intended use

SOLVAR is research and demonstration software, not a standalone medical device or a substitute for IPC judgement.

- Retrain and validate the framework on representative local history before deployment.
- Performance is pathogen-dependent and may be limited by sparse outcomes, unmeasured community importation, or incomplete colonisation-pressure estimates.
- Finalised laboratory reports introduce reporting delay.
- Alert thresholds should be reviewed for local baseline incidence and acceptable alert burden.
- Prospective evaluation is required before claims of clinical or operational benefit.
- Do not upload identifiable patient information with this project.

## Repository layout

```text
solvar/
├── solvar.py       # Forecasting, case identification, analytics, charts, and launcher
├── solvar_qt.py    # Default PySide6 desktop interface
├── README.md       # Setup, usage, methodology, and citation
├── CHANGELOG.md    # Release history
└── LICENSE         # GNU GPL v3.0
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for changes from `v0.1.1` to the current `v0.2-demo` demonstration release.

## Citation

If you use SOLVAR in research or publications, please cite:

> Chiu, E. K.-Y., Wong, S.-C., Ip, J. D., So, S. Y.-C., Yuen, K.-Y., Chiu, K. H.-Y., & Cheng, V. C.-C. (2026). SOLVAR: hybrid endemic-epidemic machine learning for early forecasting of high-incidence multidrug-resistant organism periods. *npj Antimicrobials and Resistance*. Article in Press. https://doi.org/10.1038/s44259-026-00300-w

## License

SOLVAR source code is released under the [GNU General Public License v3.0](LICENSE).
