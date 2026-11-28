"""
SOLVAR — MDRO Surveillance & Outbreak Forecasting
DEMONSTRATION BUILD (v0.2-demo)

Stripped of reviewer/deployment features (baseline comparisons, debug
report generation, sensitivity/ablation suites). Includes a Developer
Console (Ctrl+Shift+D) with pre-set outbreak scenarios, simulation-date
controls, and a synthetic demo-data generator. The default desktop
interface is implemented in PySide6 by solvar_qt.py.
"""

import os
import re
import logging
import hashlib
import threading
from datetime import datetime, timedelta
from typing import Optional, Dict, List, Tuple, Any, Set
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import nbinom

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory

import customtkinter as ctk
import tkinter as tk
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- optional deps
HAS_SKLEARN = False
try:
    from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        mean_absolute_error, mean_squared_error,
        roc_auc_score, average_precision_score,
        f1_score as sklearn_f1_score, confusion_matrix,
    )
    HAS_SKLEARN = True
    logger.info("scikit-learn loaded. ML features enabled.")
except ImportError:
    HAS_SKLEARN = False
    GradientBoostingRegressor = IsolationForest = None
    TimeSeriesSplit = LogisticRegression = None
    mean_absolute_error = mean_squared_error = roc_auc_score = None
    average_precision_score = sklearn_f1_score = confusion_matrix = None
    logger.warning("scikit-learn not available. ML features disabled.")

HAS_XGB = False
try:
    from xgboost import XGBRegressor
    HAS_XGB = True
    logger.info("XGBoost loaded. Will use XGB as primary estimator.")
except ImportError:
    HAS_XGB = False
    XGBRegressor = None

HAS_SHAP = False
try:
    import shap
    HAS_SHAP = True
    logger.info("SHAP loaded. Explainable AI enabled.")
except ImportError:
    HAS_SHAP = False
    shap = None
    logger.warning("shap not available. SHAP explanations disabled.")


# ---------------------------------------------------------------- tooltip infra
CHART_INFO_TEXTS = {
    "stock_chart": (
        "📊 Incidence Trend & Forecast\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Solid line: Observed case counts per period\n"
        "Dashed tail: Incomplete (partial) current period\n"
        "Blue SMA: Short-term moving average\n"
        "Yellow SMA: Long-term moving average\n"
        "Shaded band: Bollinger Bands (±2σ volatility)\n"
        "Dashed purple: ML Only forecast\n"
        "Solid cyan: SOLVAR Forecast"
    ),
    "heatmap": (
        "🏥 Ward Incidence Heatmap\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Case distribution across wards over time.\n"
        "Brighter cells = more cases in that period.\n"
        "Identifies ward-level hotspots to guide\n"
        "targeted infection control interventions."
    ),
    "ward_burden": (
        "Ward Burden — Recent 28 Days\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Ranks wards by incident MDRO cases in the recent 28-day window.\n"
        "Use this view to prioritize ward rounds, environmental cleaning,\n"
        "and targeted infection-control review."
    ),
    "outbreak_risk": (
        "Prospective Outbreak Risk\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Bars show SOLVAR outbreak probability for each forecast horizon.\n"
        "The dashed line is the calibrated decision threshold.\n"
        "Probabilities above threshold warrant clinical review."
    ),
    "expected_cases": (
        "Expected Case Forecast\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Expected incident cases for each prospective horizon.\n"
        "Use alongside outbreak probability for resource planning;\n"
        "probability and expected case count describe different risks."
    ),
    "colonization_pressure": (
        "Colonization Pressure & Exposure\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Colonization pressure estimates prevalent MDRO carriers in the\n"
        "rolling window. Exposed wards show the geographic footprint.\n"
        "Rising pressure can precede increased transmission risk."
    ),
    "feature_importance": (
        "🤖 ML Feature Importance (SHAP)\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "Top predictors driving the current forecast.\n\n"
        "Blue — Autoregressive lags\n"
        "Green — Rolling statistics\n"
        "Orange — Momentum / Velocity\n\n"
        "Provides clinical interpretability for the AI."
    ),
}


class ToolTip:
    def __init__(self, widget, text: str, delay: int = 400, wraplength: int = 320):
        self.widget = widget
        self.text = text
        self.delay = delay
        self.wraplength = wraplength
        self._tip: Optional[tk.Toplevel] = None
        self._after_id = None
        widget.bind("<Enter>", self._on_enter, add="+")
        widget.bind("<Leave>", self._on_leave, add="+")
        widget.bind("<Button>", self._on_leave, add="+")

    def _on_enter(self, event=None):
        self._cancel()
        self._after_id = self.widget.after(self.delay, self._show)

    def _on_leave(self, event=None):
        self._cancel()
        self._destroy()

    def _cancel(self):
        if self._after_id:
            self.widget.after_cancel(self._after_id)
            self._after_id = None

    def _show(self):
        if self._tip:
            return
        try:
            x = self.widget.winfo_rootx() + 20
            y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        except tk.TclError:
            return
        tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        try:
            tw.attributes("-topmost", True)
        except Exception:
            pass
        frame = tk.Frame(tw, bg="#1e293b", bd=1, relief="solid",
                         highlightbackground="#475569", highlightthickness=1)
        frame.pack()
        tk.Label(frame, text=self.text, justify="left",
                 bg="#1e293b", fg="#e2e8f0", font=("Segoe UI", 9),
                 padx=8, pady=6, wraplength=self.wraplength).pack()
        self._tip = tw

    def _destroy(self):
        if self._tip:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None


class ChartInfoTooltip:
    def __init__(self, fig: plt.Figure, tk_canvas_widget):
        self.fig = fig
        self.tk_canvas = tk_canvas_widget
        self._regions: List[Tuple[int, plt.Axes, str]] = []
        self._tip: Optional[tk.Toplevel] = None
        self._active_ax_id: Optional[int] = None
        fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        fig.canvas.mpl_connect("figure_leave_event", self._on_leave)

    def register(self, ax: plt.Axes, info_text: str):
        ax.text(0.985, 0.93, "ℹ", transform=ax.transAxes,
                fontsize=11, color="#64748b", alpha=0.5,
                ha="right", va="top", fontweight="bold",
                bbox=dict(facecolor="#111538", alpha=0.8,
                          edgecolor="#334155", boxstyle="round,pad=0.15",
                          linewidth=0.5), zorder=100)
        self._regions.append((id(ax), ax, info_text))

    def _on_motion(self, event):
        if event.inaxes is None:
            self._dismiss()
            return
        ax_id = id(event.inaxes)
        match = None
        for rid, ax, text in self._regions:
            if rid == ax_id:
                match = (ax, text)
                break
        if match is None:
            self._dismiss()
            return
        ax, text = match
        try:
            inv = ax.transAxes.inverted()
            ax_x, ax_y = inv.transform((event.x, event.y))
        except Exception:
            self._dismiss()
            return
        if ax_x > 0.91 and ax_y > 0.82:
            if self._active_ax_id != ax_id:
                self._active_ax_id = ax_id
                self._show_tip(event, text)
        else:
            self._dismiss()

    def _on_leave(self, event):
        self._dismiss()

    def _show_tip(self, event, text: str):
        self._dismiss()
        try:
            canvas_h = self.tk_canvas.winfo_height()
            sx = self.tk_canvas.winfo_rootx() + int(event.x) + 15
            sy = self.tk_canvas.winfo_rooty() + max(int(canvas_h - event.y) - 10, 0)
        except Exception:
            return
        tw = tk.Toplevel(self.tk_canvas)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{sx}+{sy}")
        try:
            tw.attributes("-topmost", True)
        except Exception:
            pass
        tw.configure(bg="#0f172a")
        frame = tk.Frame(tw, bg="#0f172a", bd=1, relief="solid",
                         highlightbackground="#475569", highlightthickness=1)
        frame.pack()
        tk.Label(frame, text=text, justify="left", bg="#0f172a",
                 fg="#e2e8f0", font=("Segoe UI", 9), padx=10, pady=8,
                 wraplength=380).pack()
        self._tip = tw

    def _dismiss(self):
        self._active_ax_id = None
        if self._tip:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None


# ---------------------------------------------------------------- MDRO registry
@dataclass
class MDRODefinition:
    key: str
    display_name: str
    full_name: str
    organism_patterns: List[str]
    resistance_drugs: List[str]
    resistance_mode: str = "any"
    min_resistant_classes: int = 1
    special_flags: Dict[str, str] = field(default_factory=dict)
    color: str = "#ef4444"
    color_dark: str = "#7f1d1d"
    glow: str = "#ff6b6b"
    icon_char: str = "●"


MDRO_REGISTRY: Dict[str, MDRODefinition] = {
    "MRSA": MDRODefinition(
        key="MRSA", display_name="MRSA",
        full_name="Methicillin-resistant Staphylococcus aureus",
        organism_patterns=["staphylococcus aureus", "s. aureus", "s.aureus", "staph aureus"],
        resistance_drugs=["OXA", "FOX", "MTH", "Oxacillin", "Cefoxitin", "Methicillin"],
        resistance_mode="any",
        color="#f59e0b", color_dark="#78350f", glow="#fbbf24", icon_char="⬤",
    ),
    "VRE": MDRODefinition(
        key="VRE", display_name="VRE",
        full_name="Vancomycin-resistant Enterococcus",
        organism_patterns=["enterococcus faecalis", "enterococcus faecium"],
        resistance_drugs=["VAN", "Vancomycin"],
        resistance_mode="any",
        color="#8b5cf6", color_dark="#4c1d95", glow="#a78bfa", icon_char="⬤",
    ),
    "CRE": MDRODefinition(
        key="CRE", display_name="CRE",
        full_name="Carbapenem-resistant Enterobacterales",
        organism_patterns=[
            "klebsiella", "escherichia", "e. coli", "e.coli",
            "enterobacter", "serratia", "citrobacter",
            "proteus", "morganella", "providencia", "raoultella",
        ],
        resistance_drugs=["IPM", "MEM", "ETP", "DOR", "Imipenem", "Meropenem", "Ertapenem", "Doripenem"],
        resistance_mode="any",
        color="#ef4444", color_dark="#7f1d1d", glow="#ff6b6b", icon_char="⬤",
    ),
    "ESBL": MDRODefinition(
        key="ESBL", display_name="ESBL-E",
        full_name="ESBL-producing Enterobacterales",
        organism_patterns=[
            "klebsiella", "escherichia", "e. coli", "e.coli",
            "enterobacter", "serratia", "citrobacter",
            "proteus", "morganella", "providencia", "raoultella",
        ],
        resistance_drugs=["CTX", "CAZ", "FEP", "CRO", "Cefotaxime", "Ceftazidime", "Cefepime", "Ceftriaxone"],
        special_flags={"ESBL": "+"},
        resistance_mode="any",
        color="#ec4899", color_dark="#831843", glow="#f472b6", icon_char="⬤",
    ),
    "MDRA": MDRODefinition(
        key="MDRA", display_name="MRAB",
        full_name="Multi-drug resistant Acinetobacter",
        organism_patterns=["acinetobacter calcoaceticus-baumannii complex", "acinetobacter baumannii"],
        resistance_drugs=[
            "IPM", "MEM", "SAM", "CAZ", "CIP", "GEN", "TZP", "SXT",
            "Imipenem", "Meropenem", "Ampicillin/Sulbactam",
            "Ceftazidime", "Ciprofloxacin", "Gentamicin",
            "Piperacillin/Tazobactam", "Trimethoprim/Sulfamethoxazole",
        ],
        resistance_mode="count", min_resistant_classes=3,
        color="#22c55e", color_dark="#14532d", glow="#4ade80", icon_char="⬤",
    ),
}


# ---------------------------------------------------------------- metric stores
@dataclass
class EEEvaluationMetrics:
    rmse: Optional[float] = None
    mae: Optional[float] = None
    pearson_r: Optional[float] = None
    auroc_ee: Optional[float] = None
    auprc_ee: Optional[float] = None
    f1_ee: Optional[float] = None
    sensitivity_ee: Optional[float] = None
    specificity_ee: Optional[float] = None
    ppv_ee: Optional[float] = None
    npv_ee: Optional[float] = None
    calibrated_threshold_ee: Optional[float] = None
    n_validation: int = 0
    n_outbreaks: int = 0
    n_non_outbreaks: int = 0
    lambda_used: float = 0.0
    alpha_used: float = 0.0
    outbreak_threshold: float = 0.0
    is_valid: bool = False
    val_actual_cases: Optional[np.ndarray] = None
    val_predicted_cases: Optional[np.ndarray] = None
    val_outbreak_true: Optional[np.ndarray] = None
    val_outbreak_prob: Optional[np.ndarray] = None
    val_outbreak_pred: Optional[np.ndarray] = None
    val_prob_thresholds_per_step: Optional[List[float]] = None
    ensembler_t1: Optional[Any] = None
    ensembler_t2: Optional[Any] = None
    ensembler_t3: Optional[Any] = None


# ---------------------------------------------------------------- core models
class MLEndemicEpidemicModel:
    def __init__(self):
        self.lambda_ = 0.0
        self.alpha_ = 1e-5

    def fit(self, ml_predictions: np.ndarray, y_true: np.ndarray, y_lag1: np.ndarray):
        residuals = y_true - ml_predictions
        mse = float(np.mean(residuals ** 2))
        mean_y = float(np.mean(y_true))

        if mean_y > 0.1 and mse > mean_y:
            alpha_est = (mse - mean_y) / (mean_y ** 2)
            self.alpha_ = min(max(alpha_est, 1e-5), 5.0)
        else:
            self.alpha_ = 1e-5

        def obj_fn(lam):
            mu = np.clip(ml_predictions + lam * y_lag1, 1e-6, None)
            n = 1.0 / self.alpha_
            p = n / (n + mu)
            log_pmf = nbinom.logpmf(y_true, n, p)
            valid = log_pmf[np.isfinite(log_pmf)]
            if len(valid) == 0:
                return 1e9
            return -np.sum(valid)

        from scipy.optimize import minimize_scalar
        upper_bound = getattr(self, "optimization_upper_bound", 3.0)
        res = minimize_scalar(obj_fn, bounds=(0.0, upper_bound), method='bounded')
        self.lambda_ = res.x if res.success else 0.0
        return self

    def predict(self, ml_prediction: float, y_lag1: float, threshold: float) -> dict:
        expected_cases = ml_prediction + (self.lambda_ * y_lag1)
        n = 1.0 / max(self.alpha_, 1e-6)
        p = n / (n + expected_cases)
        k_thresh = np.ceil(threshold)
        prob_outbreak = 1.0 - nbinom.cdf(k_thresh - 1, n, p)
        return {
            "expected_cases": expected_cases,
            "prob_outbreak": prob_outbreak,
            "ci_lower": float(nbinom.ppf(0.025, n, p)),
            "ci_upper": float(nbinom.ppf(0.975, n, p)),
            "lambda_used": self.lambda_,
            "alpha_used": self.alpha_,
        }


class OnlineExpertEnsembler:
    def __init__(self, n_experts: int, eta: float = 6.0,
                 min_class_count: int = 2, brier_eta: float = 0.5,
                 min_weight: float = 0.01,
                 brier_blend_init: float = 0.30,
                 brier_blend_min: float = 0.03):
        self.n = n_experts
        self.eta = max(float(eta), 1e-3)
        self.min_class_count = max(int(min_class_count), 1)
        self.brier_eta = max(float(brier_eta), 1e-3)
        self.min_weight = min_weight
        self.brier_blend_init = max(float(brier_blend_init), 0.0)
        self.brier_blend_min = max(float(brier_blend_min), 0.0)
        self.log_w_brier = np.zeros(n_experts, dtype=float)
        self.hist_scores: List[np.ndarray] = []
        self.hist_labels: List[int] = []

    def _auroc_weights(self) -> Optional[np.ndarray]:
        if len(self.hist_labels) < 2:
            return None
        y = np.asarray(self.hist_labels)
        if int(np.sum(y == 1)) < self.min_class_count or int(np.sum(y == 0)) < self.min_class_count:
            return None
        X = np.asarray(self.hist_scores)
        aurocs = np.full(self.n, 0.5)
        for k in range(self.n):
            try:
                aurocs[k] = roc_auc_score(y, X[:, k])
            except Exception:
                aurocs[k] = 0.5
        skill = np.clip(aurocs - 0.5, 0.0, None)
        if np.all(skill <= 1e-6):
            return None
        w = np.exp(self.eta * skill)
        w = np.maximum(w / np.sum(w), 1e-4)
        return w / np.sum(w)

    def _brier_weights(self) -> np.ndarray:
        w = np.exp(self.log_w_brier - np.max(self.log_w_brier))
        w = w / max(np.sum(w), 1e-12)
        w = np.maximum(w, self.min_weight)
        return w / np.sum(w)

    def weights(self) -> np.ndarray:
        w_auc = self._auroc_weights()
        w_brier = self._brier_weights()
        if w_auc is None:
            return w_brier
        n_rounds = max(len(self.hist_labels), 1)
        brier_frac = max(self.brier_blend_min, self.brier_blend_init / np.sqrt(n_rounds))
        blended = (1.0 - brier_frac) * w_auc + brier_frac * w_brier
        return blended / np.sum(blended)

    def combine(self, expert_probs: np.ndarray) -> float:
        w = self.weights()
        p = np.clip(np.asarray(expert_probs, dtype=float), 1e-4, 1.0 - 1e-4)
        logits = np.log(p / (1.0 - p))
        combined_logit = float(np.clip(np.dot(w, logits), -30.0, 30.0))
        return float(1.0 / (1.0 + np.exp(-combined_logit)))

    def update(self, expert_probs: np.ndarray, outcome: int) -> None:
        expert_probs = np.asarray(expert_probs, dtype=float)
        losses = (expert_probs - float(outcome)) ** 2
        self.log_w_brier = self.log_w_brier - self.brier_eta * losses
        self.log_w_brier = self.log_w_brier - np.max(self.log_w_brier)
        self.hist_scores.append(expert_probs.copy())
        self.hist_labels.append(int(outcome))


# ---------------------------------------------------------------- config
@dataclass
class DashboardConfig:
    DEFAULT_AGGREGATION: str = "weekly"
    LOOKBACK_DAYS: int = 3650
    FORECAST_PERIODS: int = 12
    SMA_SHORT: int = 4
    SMA_LONG: int = 12
    EMA_SPAN: int = 8
    BOLLINGER_PERIOD: int = 7
    BOLLINGER_STD: float = 2.0
    ML_ENABLED: bool = True
    ML_MIN_DATA_POINTS: int = 20
    ML_MAX_FEATURE_SAMPLE_RATIO: float = 0.15
    ML_ABSOLUTE_MAX_FEATURES: int = 8
    ML_CORRELATION_PRUNE_THRESHOLD: float = 0.75
    ML_DECAY_HALF_LIFE_RATIO: float = 0.35
    SOLVAR_EE_PARAM_SMOOTHING: float = 0.35
    SOLVAR_HEDGE_AUROC_ETA: float = 6.0
    SOLVAR_HEDGE_BRIER_ETA: float = 0.5
    SOLVAR_HEDGE_MIN_WEIGHT: float = 0.01
    SOLVAR_HEDGE_MIN_CLASS_COUNT: int = 2
    SOLVAR_HEDGE_BRIER_BLEND_INIT: float = 0.30
    SOLVAR_HEDGE_BRIER_BLEND_MIN: float = 0.03
    EE_LAMBDA_UPPER_BOUND: float = 3.0
    ANOMALY_CONTAMINATION: float = 0.08
    DROP_INCOMPLETE_PERIOD: bool = True
    OUTBREAK_Z_SCORE: float = 1.0
    OUTBREAK_ROLLING_WINDOW: int = 26
    OUTBREAK_MIN_FLOOR: float = 3.0
    WF_MIN_VALIDATION_POINTS: int = 5
    WF_MAX_EVAL_POINTS: int = 96
    WF_TARGET_SESSIONS: int = 96
    WF_MIN_TRAIN_FLOOR: int = 100
    INCLUDE_MULTIHORIZON: bool = True
    DEDUP_WINDOW_DAYS: int = 7
    CP_WINDOW_DAYS: int = 7
    SPARKLINE_MAX_POINTS: int = 26
    ALERT_ENABLE_CRITICAL: bool = True
    ALERT_ENABLE_HIGH: bool = True
    ALERT_ENABLE_MEDIUM: bool = True
    ALERT_ENABLE_INFO: bool = True
    ALERT_ENABLE_PREDICTIVE: bool = True
    ALERT_SOLVAR_CRITICAL_P: float = 0.80
    ALERT_SOLVAR_CRITICAL_MARGIN: float = 0.40
    ALERT_SOLVAR_HIGH_P: float = 0.60
    ALERT_SOLVAR_HIGH_MARGIN: float = 0.25
    ALERT_SOLVAR_MEDIUM_MARGIN: float = 0.10
    BG_PRIMARY: str = "#070b14"
    BG_SECONDARY: str = "#0c1220"
    BG_CARD: str = "#111a2c"
    GRID_COLOR: str = "#243047"
    TEXT_PRIMARY: str = "#f1f5f9"
    TEXT_SECONDARY: str = "#94a3b8"
    TEXT_MUTED: str = "#64748b"
    ACCENT_COLOR: str = "#2dd4bf"
    ACCENT_HOVER: str = "#14b8a6"
    POSITIVE_COLOR: str = "#34d399"
    NEGATIVE_COLOR: str = "#fb7185"
    NEUTRAL_COLOR: str = "#64748b"
    EXCLUDED_COLUMNS: Set[str] = field(default_factory=lambda: {
        'PatientType', 'Specimen', 'Ward', 'Hospital', 'Organism',
        'PatientHosp', 'HN', 'MRN', 'PatientID', 'PatientKey',
        'RptReadyDate', 'IsolateID', 'Bed', 'AdmDate', 'DischargeDate',
        'LastWard', 'LastBed', 'Unit', 'Dest', 'LOS', 'CollectDate',
        'AcquiredHr', 'LabNo', 'TestCode', 'TestDesc', 'NewCase',
        'OrganismSeq', 'PerformHosp', 'RequestHosp', 'source_file',
        'upload_timestamp', 'exposed_wards',
    })


# ---------------------------------------------------------------- case ID
class MDROCaseIdentifier:
    DEDUP_WINDOW_DAYS: int = 7

    def __init__(self, config: "DashboardConfig"):
        self.config = config
        self._abx_columns: List[str] = []
        self.DEDUP_WINDOW_DAYS = int(getattr(config, "DEDUP_WINDOW_DAYS", 7))

    def _detect_abx_columns(self, df: pd.DataFrame) -> List[str]:
        candidates = []
        for col in df.columns:
            if col in self.config.EXCLUDED_COLUMNS:
                continue
            upper = df[col].astype(str).str.upper()
            if upper.isin(["S", "I", "R"]).any():
                candidates.append(col)
        self._abx_columns = candidates
        return candidates

    @staticmethod
    def _build_organism_mask(org_series: pd.Series, patterns: List[str]) -> pd.Series:
        regex = "|".join(re.escape(p) for p in patterns)
        return org_series.str.contains(regex, na=False, regex=True)

    def _map_drugs_to_columns(self, definition: "MDRODefinition") -> List[str]:
        matched, used = [], set()
        for drug in definition.resistance_drugs:
            drug_lower = drug.lower()
            for col in self._abx_columns:
                if col in used:
                    continue
                if drug_lower == col.lower() or drug_lower in col.lower():
                    matched.append(col)
                    used.add(col)
                    break
        return matched

    def _build_resistance_mask(self, df: pd.DataFrame, definition: "MDRODefinition") -> pd.Series:
        flag_mask = pd.Series(False, index=df.index)
        if definition.special_flags:
            for col_name, required_val in definition.special_flags.items():
                if col_name in df.columns:
                    flag_mask |= (df[col_name].astype(str).str.strip() == required_val)
            if not definition.resistance_drugs:
                return flag_mask

        mapped_cols = self._map_drugs_to_columns(definition)
        if not mapped_cols and not definition.special_flags:
            return pd.Series(True, index=df.index)

        resistant_count = pd.Series(0, index=df.index, dtype=int)
        for col in mapped_cols:
            resistant_count += df[col].astype(str).str.upper().str.strip().eq("R").astype(int)

        if definition.resistance_mode == "count":
            drug_mask = resistant_count >= definition.min_resistant_classes
        else:
            drug_mask = resistant_count >= 1
        return flag_mask | drug_mask if definition.special_flags else drug_mask

    def _apply_deduplication(self, cases_df: pd.DataFrame) -> pd.DataFrame:
        if cases_df.empty:
            cases_df["is_incident"] = pd.Series(dtype=bool)
            return cases_df
        df = cases_df.sort_values(["patient_key", "mdro_type", "date"]).reset_index(drop=True)
        is_incident = np.zeros(len(df), dtype=bool)
        for _, group in df.groupby(["patient_key", "mdro_type"], sort=False):
            idx = group.index.values
            dates = group["date"].values
            is_incident[idx[0]] = True
            last_inc = dates[0]
            for i in range(1, len(idx)):
                gap = (pd.Timestamp(dates[i]) - pd.Timestamp(last_inc)).days
                if gap >= self.DEDUP_WINDOW_DAYS:
                    is_incident[idx[i]] = True
                    last_inc = dates[i]
        df["is_incident"] = is_incident
        return df

    def identify(self, df: pd.DataFrame) -> pd.DataFrame:
        empty_cols = ["date", "patient_key", "hn", "ward", "bed", "organism",
                      "mdro_type", "mdro_name", "los", "sex", "age", "specialty", "is_incident"]
        empty_result = pd.DataFrame(columns=empty_cols)
        if df.empty:
            return empty_result

        self._detect_abx_columns(df)
        if "RptReadyDate" not in df.columns:
            logger.warning("Date column 'RptReadyDate' not found.")
            return empty_result

        work = df.copy()
        work["_parsed_date"] = pd.to_datetime(work["RptReadyDate"], errors="coerce")
        work = work.dropna(subset=["_parsed_date"])
        work["_org_lower"] = work["Organism"].astype(str).str.strip().str.lower()
        work = work[work["_org_lower"].ne("") & work["_org_lower"].ne("nan")]
        if work.empty:
            return empty_result

        all_records: List[pd.DataFrame] = []
        for mdro_key, defn in MDRO_REGISTRY.items():
            combined = (self._build_organism_mask(work["_org_lower"], defn.organism_patterns)
                        & self._build_resistance_mask(work, defn))
            matched = work.loc[combined]
            if matched.empty:
                continue
            pk_col = (matched["PatientKey"].astype(str) if "PatientKey" in matched.columns
                      else (matched["HN"].astype(str) if "HN" in matched.columns
                            else pd.Series("", index=matched.index)))
            all_records.append(pd.DataFrame({
                "date": matched["_parsed_date"].values,
                "patient_key": pk_col.values,
                "hn": matched["HN"].astype(str).values if "HN" in matched.columns else np.full(len(matched), ""),
                "ward": matched["Ward"].astype(str).values if "Ward" in matched.columns else np.full(len(matched), ""),
                "bed": matched["Bed"].astype(str).values if "Bed" in matched.columns else np.full(len(matched), ""),
                "organism": matched["Organism"].astype(str).values,
                "mdro_type": mdro_key,
                "mdro_name": defn.display_name,
                "sex": matched["Sex"].astype(str).values if "Sex" in matched.columns else np.full(len(matched), ""),
                "age": (pd.to_numeric(matched["Age"], errors="coerce").values
                        if "Age" in matched.columns else np.full(len(matched), np.nan)),
                "specialty": (matched["Specialty"].astype(str).values
                              if "Specialty" in matched.columns else np.full(len(matched), "")),
                "los": (pd.to_numeric(matched["LOS"], errors="coerce").values
                        if "LOS" in matched.columns else np.full(len(matched), np.nan)),
            }))
        if not all_records:
            return empty_result
        result = pd.concat(all_records, ignore_index=True)
        result["date"] = pd.to_datetime(result["date"])
        result.sort_values("date", inplace=True)
        result.reset_index(drop=True, inplace=True)
        return self._apply_deduplication(result)

    @staticmethod
    def compute_colonization_pressure(cases_df: pd.DataFrame, freq: str = "D",
                                      window_days: int = 7, ward_filter: Optional[str] = None,
                                      max_date: Optional[pd.Timestamp] = None) -> Dict[str, pd.DataFrame]:
        if cases_df.empty:
            return {}
        df = cases_df.copy()
        if ward_filter and ward_filter != "All":
            df = df[df["ward"] == ward_filter]
        results: Dict[str, pd.DataFrame] = {}
        for mdro_key in df["mdro_type"].unique():
            subset = df[df["mdro_type"] == mdro_key].copy()
            if subset.empty:
                continue
            min_date = subset["date"].min().normalize()
            effective_max = max_date if max_date is not None else pd.Timestamp.now().normalize()
            date_range = pd.date_range(min_date, effective_max, freq="D")

            incident_daily = (subset[subset["is_incident"]]
                              .groupby(subset.loc[subset["is_incident"], "date"].dt.normalize())
                              .size().reindex(date_range, fill_value=0))
            los_daily = (subset[subset["is_incident"]]
                         .groupby(subset.loc[subset["is_incident"], "date"].dt.normalize())["los"]
                         .mean().reindex(date_range).ffill().bfill().fillna(14.0))

            patient_keys = subset["patient_key"].values
            case_dates = subset["date"].dt.normalize().values.astype("datetime64[D]")
            window_td = np.timedelta64(window_days, "D")
            cp = np.zeros(len(date_range), dtype=int)
            ew = np.zeros(len(date_range), dtype=int)
            ward_vals = subset["ward"].values
            for i, t in enumerate(date_range):
                t_np = np.datetime64(t, "D")
                mask = (case_dates <= t_np) & (case_dates >= t_np - window_td)
                cp[i] = len(np.unique(patient_keys[mask]))
                ew[i] = len(np.unique(ward_vals[mask]))

            combined = pd.DataFrame({"date": date_range,
                                     "incident_cases": incident_daily.values,
                                     "colonization_pressure": cp,
                                     "exposed_wards": ew,
                                     "mean_los": los_daily.values})
            if freq != "D":
                combined = (combined.set_index("date").resample(freq)
                            .agg({"incident_cases": "sum", "colonization_pressure": "mean",
                                  "exposed_wards": "max", "mean_los": "mean"}).reset_index())
            results[mdro_key] = combined
        return results


# ---------------------------------------------------------------- TS engine
class TimeSeriesEngine:
    @staticmethod
    def sma(data: np.ndarray, period: int) -> np.ndarray:
        if len(data) < period:
            return np.full_like(data, np.nan, dtype=float)
        kernel = np.ones(period) / period
        sma_vals = np.convolve(data, kernel, mode="full")[: len(data)]
        sma_vals[: period - 1] = np.nan
        return sma_vals

    @staticmethod
    def ema(data: np.ndarray, span: int) -> np.ndarray:
        alpha = 2.0 / (span + 1)
        result = np.empty_like(data, dtype=float)
        result[0] = data[0]
        for i in range(1, len(data)):
            result[i] = alpha * data[i] + (1 - alpha) * result[i - 1]
        return result

    @staticmethod
    def bollinger_bands(data: np.ndarray, period: int = 7, num_std: float = 2.0):
        middle = TimeSeriesEngine.sma(data, period)
        std = np.full_like(data, np.nan, dtype=float)
        for i in range(period - 1, len(data)):
            std[i] = np.std(data[i - period + 1: i + 1], ddof=0)
        return middle, middle + num_std * std, np.maximum(middle - num_std * std, 0)

    @staticmethod
    def is_sparse(data: np.ndarray, zero_frac_threshold: float = 0.80, min_nonzero: int = 5) -> bool:
        if len(data) == 0:
            return True
        nonzero = np.count_nonzero(data)
        return (1.0 - nonzero / len(data)) > zero_frac_threshold or nonzero < min_nonzero

    @staticmethod
    def compute_all_indicators(data: np.ndarray, config: "DashboardConfig",
                               colonization_pressure: Optional[np.ndarray] = None) -> Dict[str, Any]:
        results: Dict[str, Any] = {"raw": data}
        results["is_sparse"] = TimeSeriesEngine.is_sparse(data)
        results["sma_short"] = TimeSeriesEngine.sma(data, config.SMA_SHORT)
        results["sma_long"] = TimeSeriesEngine.sma(data, config.SMA_LONG)
        results["ema"] = TimeSeriesEngine.ema(data, config.EMA_SPAN)
        bb_mid, bb_up, bb_low = TimeSeriesEngine.bollinger_bands(
            data, config.BOLLINGER_PERIOD, config.BOLLINGER_STD)
        results["bb_middle"], results["bb_upper"], results["bb_lower"] = bb_mid, bb_up, bb_low
        if colonization_pressure is not None and len(colonization_pressure) == len(data):
            results["colonization_pressure"] = colonization_pressure
        else:
            results["colonization_pressure"] = None
        return results


@dataclass
class MDROAlert:
    severity: str
    mdro_type: str
    title: str
    message: str
    value: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    shap_explanation: Optional[str] = None
    is_predictive: bool = False


# ---------------------------------------------------------------- SOLVAR pipeline
class SOLVARPipeline:
    FORECAST_QUANTILES: Tuple[float, ...] = (0.10, 0.50, 0.90)
    MIN_NONZERO_HURDLE: int = 10
    MIN_NONZERO_REGRESSOR: int = 5
    H_N_EST: int = 50
    H_MAX_DEPTH: int = 2
    H_LR: float = 0.05

    def __init__(self, config: "DashboardConfig"):
        self.config = config

    def _create_tweedie_estimator(self, n_estimators=50, max_depth=2, learning_rate=0.05):
        if HAS_XGB:
            return XGBRegressor(
                n_estimators=n_estimators, max_depth=max_depth,
                learning_rate=learning_rate, subsample=0.7,
                colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=1.0,
                random_state=42, verbosity=0, objective='reg:squarederror')
        return GradientBoostingRegressor(
            loss='quantile', alpha=0.5, n_estimators=n_estimators,
            max_depth=max_depth, learning_rate=learning_rate,
            subsample=0.7, random_state=42)

    @staticmethod
    def _create_quantile_estimator(quantile: float, n_estimators=50, max_depth=2, learning_rate=0.05):
        return GradientBoostingRegressor(
            loss='quantile', alpha=quantile, n_estimators=n_estimators,
            max_depth=max_depth, learning_rate=learning_rate,
            subsample=0.7, random_state=42)

    def _build_feature_matrix(self, ts: pd.DataFrame, mdro_key: str) -> Tuple[pd.DataFrame, str]:
        df = ts.copy()
        n = len(df)
        cp_vals = df["colonization_pressure"].values.astype(float)
        ic_vals = df["incident_cases"].values.astype(float)
        cp_safe = np.maximum(cp_vals, 1.0)
        df["beta_t"] = ic_vals / cp_safe
        n_eff = max(int(np.sum(df["beta_t"].values > 0)), int(n * 0.5))

        for lag in [1, 2]:
            if lag < n:
                df[f"lag_beta_{lag}"] = df["beta_t"].shift(lag)
        if 1 < n:
            df["lag_count_1"] = df["incident_cases"].shift(1)
        df["diff_beta_1"] = df["beta_t"].diff(1).shift(1)
        if "colonization_pressure" in df.columns:
            df["lag_cp_1"] = df["colonization_pressure"].shift(1)

        if n >= 60:
            if 3 < n:
                df["lag_beta_3"] = df["beta_t"].shift(3)
            beta_shifted = df["beta_t"].shift(1)
            roll_win = 3 if n < 100 else 7
            df[f"roll_mean_beta_{roll_win}"] = beta_shifted.rolling(roll_win, min_periods=2).mean()
            df[f"roll_std_beta_{roll_win}"] = beta_shifted.rolling(roll_win, min_periods=2).std().fillna(0)
            if 2 < n:
                df["lag_count_2"] = df["incident_cases"].shift(2)
            if "colonization_pressure" in df.columns:
                df["cp_change"] = df["colonization_pressure"].diff(1).shift(1)
                if n_eff >= 120:
                    if 4 < n:
                        df["lag_beta_4"] = df["beta_t"].shift(4)
                    df["roll_mean_beta_7"] = beta_shifted.rolling(7, min_periods=3).mean()
                    df["roll_max_beta_7"] = beta_shifted.rolling(7, min_periods=3).max()
                    _ic_mean = float(np.mean(ic_vals)) if np.any(ic_vals > 0) else 0.01
                    _ic_var = float(np.var(ic_vals, ddof=1)) if len(ic_vals) > 1 else _ic_mean
                    if (_ic_var / max(_ic_mean, 0.01)) >= 3.0:
                        ic_lagged = df["incident_cases"].shift(1)
                        short_ema = ic_lagged.ewm(span=4, min_periods=1).mean()
                        long_ema = ic_lagged.ewm(span=12, min_periods=1).mean()
                        df["ratio_short_long"] = short_ema / long_ema.clip(lower=0.01)
                    for cp_lag in [2, 3]:
                        if cp_lag < n:
                            df[f"lag_cp_{cp_lag}"] = df["colonization_pressure"].shift(cp_lag)
                if "date" in df.columns:
                    agg_mode = str(self.config.DEFAULT_AGGREGATION).lower()
                    if "daily" in agg_mode:
                        dow = df["date"].dt.dayofweek.astype(float)
                        doy = df["date"].dt.dayofyear.astype(float)
                        df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
                        df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
                        df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
                        df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
                    elif "weekly" in agg_mode:
                        iso_week = df["date"].dt.isocalendar().week.astype(int).astype(float)
                        month = df["date"].dt.month.astype(float)
                        df["week_sin"] = np.sin(2 * np.pi * iso_week / 52.0)
                        df["week_cos"] = np.cos(2 * np.pi * iso_week / 52.0)
                        df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
                        df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
                    elif "monthly" in agg_mode:
                        month = df["date"].dt.month.astype(float)
                        df["month_sin"] = np.sin(2 * np.pi * month / 12.0)
                        df["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        return df, "beta_t"

    @staticmethod
    def _select_features_lasso(X, y, feature_names, max_features, min_features=5):
        min_features = min(min_features, max_features)
        from sklearn.linear_model import LassoCV, RidgeCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.exceptions import ConvergenceWarning

        X_sc = StandardScaler().fit_transform(X)
        n_splits = min(3, max(2, len(X) // 10))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                lasso = LassoCV(cv=tscv, max_iter=50000, tol=1e-3, random_state=42,
                                n_jobs=1, eps=1e-3, n_alphas=50)
                lasso.fit(X_sc, y)
            coef_abs = np.abs(lasso.coef_)
            nonzero_mask = coef_abs > 1e-8
            n_selected = int(np.sum(nonzero_mask))
        except Exception:
            n_selected = 0
            coef_abs = np.zeros(X.shape[1])
            nonzero_mask = np.zeros(X.shape[1], dtype=bool)

        if n_selected < min_features:
            try:
                ridge = RidgeCV(cv=tscv)
                ridge.fit(X_sc, y)
                coef_abs = np.abs(ridge.coef_)
            except Exception:
                coef_abs = np.ones(X.shape[1])
            selected_idx = sorted(np.argsort(coef_abs)[-min(max_features, X.shape[1]):].tolist())
        elif n_selected > max_features:
            nz = np.where(nonzero_mask)[0]
            selected_idx = sorted(nz[np.argsort(coef_abs[nz])[-max_features:]].tolist())
        else:
            selected_idx = sorted(np.where(nonzero_mask)[0].tolist())
        if len(selected_idx) < min_features:
            selected_idx = sorted(np.argsort(coef_abs)[-min(min_features, X.shape[1]):].tolist())
        return selected_idx, [feature_names[i] for i in selected_idx]

    @staticmethod
    def _get_correlation_pruned_indices(X, y, feature_names, corr_threshold=0.95):
        if X.shape[1] <= 1:
            return list(range(X.shape[1])), list(feature_names), []
        try:
            X_df = pd.DataFrame(X, columns=feature_names)
            corr_abs = X_df.corr().abs().fillna(0.0)
            upper = corr_abs.where(np.triu(np.ones(corr_abs.shape), k=1).astype(bool))
            y_ser = pd.Series(y).astype(float)
            target_scores = {}
            for i, name in enumerate(feature_names):
                xv = pd.Series(X[:, i]).astype(float)
                if xv.nunique(dropna=True) <= 1:
                    target_scores[name] = 0.0
                else:
                    c = xv.corr(y_ser)
                    target_scores[name] = abs(float(c)) if pd.notna(c) else 0.0
            to_drop: Set[str] = set()
            for col in upper.columns:
                for row_name in upper.index[upper[col] >= corr_threshold].tolist():
                    if row_name in to_drop or col in to_drop:
                        continue
                    rs, cs = target_scores.get(row_name, 0.0), target_scores.get(col, 0.0)
                    if rs < cs:
                        to_drop.add(row_name)
                    elif cs < rs:
                        to_drop.add(col)
                    else:
                        to_drop.add(sorted([row_name, col])[1])
            keep_idx = [i for i, nm in enumerate(feature_names) if nm not in to_drop]
            if not keep_idx and X.shape[1] > 0:
                keep_idx = [0]
            return (keep_idx, [feature_names[i] for i in keep_idx],
                    [nm for nm in feature_names if nm in to_drop])
        except Exception:
            return list(range(X.shape[1])), list(feature_names), []

    def _train_multistep_hurdle_models(self, X, beta_t, X_last, forecast_periods,
                                       colonization_pressure=None):
        n = len(beta_t)
        q_preds: Dict[str, np.ndarray] = {
            f"q{int(q * 100)}": np.zeros(forecast_periods) for q in self.FORECAST_QUANTILES}
        h1_median_model = None

        for h in range(1, forecast_periods + 1):
            if h >= n - self.MIN_NONZERO_REGRESSOR:
                last_beta = float(beta_t[-1]) if len(beta_t) > 0 else 0.0
                for q_key in q_preds:
                    q_preds[q_key][h - 1] = max(last_beta, 0.0)
                continue
            X_h, y_h = X[: n - h], beta_t[h: n]
            cp_h = colonization_pressure[: n - h] if colonization_pressure is not None else None
            valid = np.all(np.isfinite(X_h), axis=1) & np.isfinite(y_h)
            X_h, y_h = X_h[valid], y_h[valid]
            if cp_h is not None:
                cp_h = cp_h[valid]
            if len(X_h) < self.MIN_NONZERO_REGRESSOR:
                for q_key in q_preds:
                    q_preds[q_key][h - 1] = max(float(beta_t[-1]), 0.0)
                continue

            y_binary = (y_h > 0).astype(int)
            n_positive, n_zero = int(np.sum(y_binary)), len(y_binary) - int(np.sum(y_binary))
            if n_positive >= self.MIN_NONZERO_HURDLE and n_zero >= 3:
                try:
                    base_weight = n_zero / n_positive if n_positive > 0 else 1.0
                    adj = np.clip(min(n_positive, 50) / 20.0, 0.3, 1.0)
                    if HAS_XGB:
                        from xgboost import XGBClassifier
                        clf = XGBClassifier(
                            n_estimators=max(self.H_N_EST // 2, 20), max_depth=self.H_MAX_DEPTH,
                            learning_rate=self.H_LR, scale_pos_weight=base_weight * adj,
                            eval_metric='aucpr', objective='binary:logistic',
                            random_state=42, verbosity=0)
                    else:
                        clf = LogisticRegression(penalty='l2', C=1.0, class_weight='balanced',
                                                 max_iter=500, random_state=42, solver='lbfgs')
                    clf.fit(X_h, y_binary)
                    p_nonzero = float(np.clip(clf.predict_proba(X_last.reshape(1, -1))[0, 1], 0.0, 1.0))
                except Exception:
                    p_nonzero = n_positive / max(len(y_binary), 1)
            else:
                p_nonzero = n_positive / max(len(y_binary), 1) if n_positive < len(y_binary) else 1.0

            nz = y_h > 0
            X_nz, y_nz = X_h[nz], y_h[nz]
            sw = np.maximum(cp_h[nz], 1.0) if cp_h is not None else None
            eff_ne = max(self.H_N_EST // max(1, (h - 1) // 4), 20)

            if len(X_nz) >= self.MIN_NONZERO_REGRESSOR:
                for q in self.FORECAST_QUANTILES:
                    q_key = f"q{int(q * 100)}"
                    try:
                        model = (self._create_tweedie_estimator(eff_ne, self.H_MAX_DEPTH, self.H_LR)
                                 if q == 0.50 else
                                 self._create_quantile_estimator(q, eff_ne, self.H_MAX_DEPTH, self.H_LR))
                        model.fit(X_nz, y_nz, sample_weight=sw)
                        q_preds[q_key][h - 1] = max(p_nonzero * float(model.predict(X_last.reshape(1, -1))[0]), 0.0)
                        if h == 1 and q == 0.50:
                            h1_median_model = model
                    except Exception:
                        q_preds[q_key][h - 1] = max(p_nonzero * float(np.quantile(y_nz, q)), 0.0)
            elif np.any(y_h > 0):
                nz_vals = y_h[y_h > 0]
                for q in self.FORECAST_QUANTILES:
                    q_preds[f"q{int(q * 100)}"][h - 1] = max(p_nonzero * float(np.quantile(nz_vals, q)), 0.0)

        for i in range(forecast_periods):
            q_preds["q10"][i] = min(q_preds["q10"][i], q_preds["q50"][i])
            q_preds["q90"][i] = max(q_preds["q90"][i], q_preds["q50"][i])
        return q_preds, h1_median_model

    @staticmethod
    def _extract_estimator(model):
        if hasattr(model, 'steps'):
            return model.steps[-1][1]
        if hasattr(model, 'best_estimator_'):
            return model.best_estimator_
        return model

    @staticmethod
    def compute_shap_importance(model, X, feature_names) -> Optional[pd.DataFrame]:
        if not HAS_SHAP or model is None:
            return None
        try:
            explainer = shap.TreeExplainer(model)
            n = X.shape[0]
            X_bg = X[np.linspace(0, n - 1, 200).astype(int)] if n > 200 else X
            sv = np.asarray(explainer.shap_values(X_bg))
            if sv.ndim == 3:
                sv = sv[0] if sv.shape[0] <= 2 else sv.mean(axis=0)
            mean_abs = np.mean(np.abs(sv), axis=0).ravel()
            if mean_abs.shape[0] != len(feature_names):
                return None
            return pd.DataFrame({"feature": feature_names, "importance": mean_abs}
                                ).sort_values("importance", ascending=False)
        except Exception:
            return None

    @staticmethod
    def generate_shap_explanation(model, X_last, feature_names, top_k=3) -> Optional[str]:
        if not HAS_SHAP or model is None:
            return None
        try:
            sv = shap.TreeExplainer(model).shap_values(X_last.reshape(1, -1))[0]
            abs_sv = np.abs(sv)
            total = np.sum(abs_sv) + 1e-8
            parts = []
            for idx in np.argsort(abs_sv)[-top_k:][::-1]:
                parts.append(f"{feature_names[idx]} {'↑' if sv[idx] > 0 else '↓'} ({abs_sv[idx] / total * 100:.0f}%)")
            return "Driven by: " + ", ".join(parts)
        except Exception:
            return None

    @staticmethod
    def _nb_outbreak_prob_array(mu, alpha, threshold) -> np.ndarray:
        n_disp = 1.0 / max(alpha, 1e-6)
        mu_c = np.clip(np.asarray(mu, dtype=float), 1e-6, None)
        p = n_disp / (n_disp + mu_c)
        return 1.0 - nbinom.cdf(np.ceil(threshold) - 1, n_disp, p)

    @staticmethod
    def _compute_dynamic_outbreak_threshold(incident_cases, z_score=1.0,
                                            rolling_window=26, min_floor=4.0) -> float:
        n = len(incident_cases)
        if n < 3:
            return min_floor
        recent = incident_cases[-min(rolling_window, n):].astype(float)
        med, mean_val = np.median(recent), np.mean(recent)
        if med <= 3.0:
            return max(float(np.percentile(recent, 90)), med * 2.5, min_floor)
        mad = np.median(np.abs(recent - med))
        robust_sigma = mad * 1.4826 or 0.5
        threshold = med + z_score * robust_sigma
        if mean_val > 0 and threshold < mean_val * 1.30:
            threshold = max(float(np.percentile(recent, 80)) * 1.15,
                            med + 1.75 * robust_sigma, min_floor)
        pct_95 = float(np.percentile(recent, 95))
        if threshold > pct_95 and pct_95 > min_floor:
            threshold = pct_95
        return max(threshold, min_floor)

    @staticmethod
    def _select_decision_threshold(y_true, y_prob, min_recall=0.60, max_threshold=0.35) -> float:
        """Operating threshold chosen on TRAIN scores only (Youden's J, recall floor)."""
        if len(y_true) < 8 or len(np.unique(y_true)) < 2 or len(np.unique(y_prob)) < 2:
            base = float(np.mean(y_true)) if len(y_true) else 0.0
            return float(np.clip(base + 0.05, 0.05, max_threshold))
        try:
            from sklearn.metrics import roc_curve
            fpr, tpr, thr = roc_curve(y_true, y_prob)
            j = tpr - fpr
            best, best_thr = -np.inf, None
            for i in range(len(thr)):
                if not np.isfinite(thr[i]) or tpr[i] < min_recall:
                    continue
                if j[i] > best:
                    best, best_thr = j[i], float(thr[i])
            if best_thr is None:
                valid = np.isfinite(thr)
                if np.any(valid):
                    best_thr = float(thr[valid][np.argmax(j[valid])])
            if best_thr is not None:
                return float(np.clip(best_thr, 0.05, max_threshold))
        except Exception:
            pass
        return float(np.clip(float(np.mean(y_true)) + 0.05, 0.05, max_threshold))

    def _fit_direct_binary_classifier(self, X_train, y_binary, sample_weight, X_test, odi):
        n_rows = X_train.shape[0]
        if n_rows < 8:
            return None, None, None
        if len(np.unique(y_binary)) < 2:
            return (float(np.mean(y_binary)) if len(y_binary) else 0.0), None, y_binary
        if odi < 3.0:
            n_est, lr, mcw, gamma, reg_alpha = 20, 0.01, 7, 0.5, 2.0
        elif odi < 6.0:
            n_est, lr, mcw, gamma, reg_alpha = 60, 0.03, 3, 0.15, 0.5
        else:
            n_est, lr, mcw, gamma, reg_alpha = 100, 0.03, 3, 0.1, 0.0
        n_pos, n_neg = int(np.sum(y_binary == 1)), int(np.sum(y_binary == 0))
        if n_pos < 3 or not HAS_XGB:
            clf = LogisticRegression(penalty="l2", C=0.5, class_weight="balanced",
                                     max_iter=2000, random_state=42, solver="lbfgs")
        else:
            from xgboost import XGBClassifier
            clf = XGBClassifier(n_estimators=n_est, max_depth=2, learning_rate=lr,
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=mcw,
                                gamma=gamma, reg_alpha=reg_alpha,
                                scale_pos_weight=float(n_neg / max(n_pos, 1)),
                                objective="binary:logistic", eval_metric="aucpr",
                                random_state=42, verbosity=0)
        try:
            clf.fit(X_train, y_binary, sample_weight=sample_weight)
            return (float(np.clip(float(clf.predict_proba(X_test)[0, 1]), 0.0, 1.0)),
                    clf.predict_proba(X_train)[:, 1], y_binary)
        except Exception:
            return None, None, None

    def _fit_hurdle_predict_fn(self, X_tr, y_beta_tr, w_tr,
                               n_estimators=50, max_depth=2, learning_rate=0.05):
        y_bin = (y_beta_tr > 0).astype(int)
        n_pos, n_neg = int(np.sum(y_bin)), len(y_bin) - int(np.sum(y_bin))
        clf = None
        if n_pos >= self.MIN_NONZERO_HURDLE and n_neg >= 3 and len(np.unique(y_bin)) == 2:
            try:
                if HAS_XGB:
                    from xgboost import XGBClassifier
                    clf = XGBClassifier(n_estimators=max(n_estimators // 2, 20),
                                        max_depth=max_depth, learning_rate=learning_rate,
                                        subsample=0.8, colsample_bytree=0.8,
                                        scale_pos_weight=float(n_neg / max(n_pos, 1)),
                                        objective="binary:logistic", eval_metric="aucpr",
                                        random_state=42, verbosity=0)
                else:
                    clf = LogisticRegression(penalty="l2", C=1.0, class_weight="balanced",
                                             max_iter=500, random_state=42, solver="lbfgs")
                clf.fit(X_tr, y_bin, sample_weight=w_tr)
            except Exception:
                clf = None
        nz = y_beta_tr > 0
        reg = self._create_tweedie_estimator(n_estimators, max_depth, learning_rate)
        if int(np.sum(nz)) >= self.MIN_NONZERO_REGRESSOR:
            reg.fit(X_tr[nz], y_beta_tr[nz], sample_weight=w_tr[nz])
        else:
            reg.fit(X_tr, y_beta_tr, sample_weight=w_tr)
        emp_rate = n_pos / max(len(y_bin), 1)

        def _predict(Xq):
            mag = np.maximum(reg.predict(Xq), 0.0)
            p = (np.clip(clf.predict_proba(Xq)[:, 1], 0.0, 1.0)
                 if clf is not None else np.full(Xq.shape[0], emp_rate, dtype=float))
            return np.maximum(p * mag, 0.0)
        return _predict

    @staticmethod
    def ee_forecast(ml_case_predictions, y_last, lambda_, forecast_periods) -> np.ndarray:
        expected = np.zeros(forecast_periods)
        cur = y_last
        for t in range(forecast_periods):
            cur = ml_case_predictions[t] + lambda_ * cur
            expected[t] = cur
        return expected

    # ------------------------------------------------ walk-forward validation
    def _walk_forward_ee_evaluate(self, feat_df, feature_cols, target_col,
                                  incident_cases, colonization_pressure,
                                  mdro_key="") -> "EEEvaluationMetrics":
        from sklearn.preprocessing import StandardScaler
        metrics = EEEvaluationMetrics()
        n = len(feat_df)
        min_train = max(self.config.ML_MIN_DATA_POINTS, 15, int(self.config.WF_MIN_TRAIN_FLOOR))
        val_start = max(min_train, n - int(self.config.WF_TARGET_SESSIONS))
        if val_start >= n - self.config.WF_MIN_VALIDATION_POINTS:
            return metrics

        X_all = feat_df[feature_cols].values
        names_all = list(feature_cols)
        beta_all = feat_df[target_col].values.astype(float)
        step = max(1, (n - val_start) // self.config.WF_MAX_EVAL_POINTS)

        ens = OnlineExpertEnsembler(
            3, eta=self.config.SOLVAR_HEDGE_AUROC_ETA,
            brier_eta=self.config.SOLVAR_HEDGE_BRIER_ETA,
            min_weight=self.config.SOLVAR_HEDGE_MIN_WEIGHT,
            min_class_count=self.config.SOLVAR_HEDGE_MIN_CLASS_COUNT,
            brier_blend_init=self.config.SOLVAR_HEDGE_BRIER_BLEND_INIT,
            brier_blend_min=self.config.SOLVAR_HEDGE_BRIER_BLEND_MIN)

        actual_l, pred_l, true_l, prob_l, pred_bin_l = [], [], [], [], []
        thr_used, prob_thr_used, lambda_hist, alpha_hist = [], [], [], []

        for t in range(val_start, n, step):
            try:
                X_train_full, X_test_full = X_all[:t], X_all[t: t + 1]
                y_beta = np.maximum(beta_all[:t], 0.0)
                y_cases = incident_cases[:t]

                tr_mean = float(np.mean(y_cases))
                tr_var = float(np.var(y_cases, ddof=1)) if len(y_cases) > 1 else tr_mean
                tr_odi = tr_var / max(tr_mean, 0.01)
                cap = 4 if tr_odi < 3.0 else 6 if tr_odi < 6.0 else self.config.ML_ABSOLUTE_MAX_FEATURES
                max_feat = min(max(int(t * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3), cap)

                X_tr, X_te, fnames = X_train_full, X_test_full, names_all
                if X_tr.shape[1] > max_feat or X_tr.shape[1] > 5:
                    try:
                        keep, sel = self._select_features_lasso(
                            X_tr, y_beta, fnames, max_feat, min_features=min(3, max_feat))
                        X_tr, X_te, fnames = X_tr[:, keep], X_te[:, keep], list(sel)
                    except Exception:
                        pass
                try:
                    kc, _, _ = self._get_correlation_pruned_indices(
                        X_tr, y_beta, fnames, self.config.ML_CORRELATION_PRUNE_THRESHOLD)
                    X_tr, X_te = X_tr[:, kc], X_te[:, kc]
                except Exception:
                    pass

                ob_thr = self._compute_dynamic_outbreak_threshold(
                    y_cases, z_score=self.config.OUTBREAK_Z_SCORE,
                    rolling_window=self.config.OUTBREAK_ROLLING_WINDOW,
                    min_floor=self.config.OUTBREAK_MIN_FLOOR)
                thr_used.append(ob_thr)
                y_bin = (y_cases >= ob_thr).astype(int)
                base_rate = float(np.mean(y_bin)) if len(y_bin) else 0.0
                step_prob_thr = float(np.clip(base_rate * 1.25, 0.12, 0.45))

                scaler = StandardScaler()
                X_tr_sc, X_te_sc = scaler.fit_transform(X_tr), scaler.transform(X_te)

                cp_safe = np.maximum(colonization_pressure[:t], 1.0)
                cp_naive_scale = max(float(np.mean(cp_safe)), 1.0)
                idx = np.arange(len(y_beta), dtype=float)
                hl = max(len(idx) * self.config.ML_DECAY_HALF_LIFE_RATIO, 1.0)
                w_time = 0.5 ** ((len(idx) - 1 - idx) / hl)
                w_time *= len(w_time) / max(np.sum(w_time), 1e-8)
                weights = cp_safe * w_time

                p_ml, p_train_ml, _ = self._fit_direct_binary_classifier(
                    X_tr_sc, y_bin, weights, X_te_sc, tr_odi)

                predict_beta = self._fit_hurdle_predict_fn(
                    X_tr_sc, y_beta, weights, self.H_N_EST, self.H_MAX_DEPTH, self.H_LR)

                oos_beta = np.full(len(y_beta), np.nan)
                try:
                    n_cv = min(3, max(2, len(y_beta) // 10))
                    for tri, tei in TimeSeriesSplit(n_splits=n_cv).split(X_tr_sc):
                        if len(tri) < self.MIN_NONZERO_REGRESSOR:
                            continue
                        pf = self._fit_hurdle_predict_fn(X_tr_sc[tri], y_beta[tri], weights[tri],
                                                         self.H_N_EST, self.H_MAX_DEPTH, self.H_LR)
                        oos_beta[tei] = np.maximum(pf(X_tr_sc[tei]), 0.0)
                except Exception:
                    pass
                insample = np.maximum(predict_beta(X_tr_sc), 0.0)
                nan_m = ~np.isfinite(oos_beta)
                oos_beta[nan_m] = insample[nan_m]

                naive_beta = (float(np.average(y_beta, weights=weights))
                              if np.sum(weights) > 0 else float(np.mean(y_beta)))
                mse_f = float(np.mean((oos_beta - y_beta) ** 2)) + 1e-8
                mse_n = float(np.mean((naive_beta - y_beta) ** 2)) + 1e-8
                w_feat = float(np.clip(mse_n / (mse_f + mse_n), 0.05, 0.95))
                oos_beta = w_feat * oos_beta + (1.0 - w_feat) * naive_beta

                cp_lag = np.roll(cp_safe, 1); cp_lag[0] = cp_safe[0]
                y_lag1 = np.roll(y_cases, 1); y_lag1[0] = 0
                train_nu = oos_beta * cp_lag

                ee = MLEndemicEpidemicModel()
                ee.optimization_upper_bound = self.config.EE_LAMBDA_UPPER_BOUND
                ee.fit(train_nu, y_cases, y_lag1)
                sm = self.config.SOLVAR_EE_PARAM_SMOOTHING
                if lambda_hist:
                    ee.lambda_ = sm * ee.lambda_ + (1 - sm) * lambda_hist[-1]
                    ee.alpha_ = sm * ee.alpha_ + (1 - sm) * alpha_hist[-1]
                lambda_hist.append(ee.lambda_); alpha_hist.append(ee.alpha_)

                ee_nv = MLEndemicEpidemicModel()
                ee_nv.optimization_upper_bound = self.config.EE_LAMBDA_UPPER_BOUND
                nu_nv = np.full(len(y_cases), naive_beta) * cp_naive_scale
                ee_nv.fit(nu_nv, y_cases, y_lag1)

                try:
                    if int(np.sum(y_bin)) >= 3:
                        p_tr_f = self._nb_outbreak_prob_array(
                            train_nu + ee.lambda_ * y_lag1, ee.alpha_, ob_thr)
                        p_tr_n = self._nb_outbreak_prob_array(
                            nu_nv + ee_nv.lambda_ * y_lag1, ee_nv.alpha_, ob_thr)
                        w_snap = ens.weights()
                        if p_train_ml is not None:
                            cal = w_snap[0] * p_train_ml + w_snap[1] * p_tr_f + w_snap[2] * p_tr_n
                        else:
                            w2 = w_snap[1:] / max(float(np.sum(w_snap[1:])), 1e-8)
                            cal = w2[0] * p_tr_f + w2[1] * p_tr_n
                        if len(np.unique(cal)) >= 3:
                            step_prob_thr = self._select_decision_threshold(
                                y_bin, cal, min_recall=0.70, max_threshold=0.45)
                except Exception:
                    pass
                prob_thr_used.append(step_prob_thr)

                beta_hat = max(w_feat * float(predict_beta(X_te_sc)[0])
                               + (1 - w_feat) * naive_beta, 0.0)
                cp_t = float(colonization_pressure[t - 1]) if t - 1 >= 0 else 1.0
                y_lag_t = float(incident_cases[t - 1])
                preds = ee.predict(beta_hat * max(cp_t, 1.0), y_lag_t, ob_thr)
                p_feat = float(np.clip(preds["prob_outbreak"], 1e-3, 1 - 1e-3))
                preds_nv = ee_nv.predict(naive_beta * cp_naive_scale, y_lag_t, ob_thr)
                p_naive = float(np.clip(preds_nv["prob_outbreak"], 1e-3, 1 - 1e-3))
                p_ml_c = float(np.clip(p_ml, 1e-3, 1 - 1e-3)) if p_ml is not None else p_naive

                experts = np.array([p_ml_c, p_feat, p_naive])
                prob = float(ens.combine(experts))

                actual = float(incident_cases[t])
                actual_ob = 1 if actual >= ob_thr else 0
                ens.update(experts, actual_ob)

                actual_l.append(actual)
                pred_l.append(preds["expected_cases"])
                true_l.append(actual_ob)
                prob_l.append(prob)
                pred_bin_l.append(1 if prob >= step_prob_thr else 0)
            except Exception as e:
                logger.debug(f"walk-forward step {t} failed: {e}")
                continue

        if len(actual_l) < 3:
            return metrics

        a, p = np.array(actual_l), np.array(pred_l)
        yt, yp, yb = np.array(true_l), np.array(prob_l), np.array(pred_bin_l, dtype=int)
        try:
            metrics.rmse = float(np.sqrt(mean_squared_error(a, p)))
            metrics.mae = float(mean_absolute_error(a, p))
            if len(a) >= 3 and np.std(p) > 1e-9 and np.std(a) > 1e-9:
                metrics.pearson_r = float(np.corrcoef(a, p)[0, 1])
        except Exception:
            pass
        metrics.n_validation = len(yt)
        metrics.n_outbreaks = int(np.sum(yt == 1))
        metrics.n_non_outbreaks = int(np.sum(yt == 0))
        metrics.outbreak_threshold = float(np.mean(thr_used)) if thr_used else self.config.OUTBREAK_MIN_FLOOR
        metrics.lambda_used = float(np.mean(lambda_hist)) if lambda_hist else 0.0
        metrics.alpha_used = float(np.mean(alpha_hist)) if alpha_hist else 0.0
        metrics.calibrated_threshold_ee = float(np.mean(prob_thr_used)) if prob_thr_used else 0.10
        metrics.val_actual_cases, metrics.val_predicted_cases = a, p
        metrics.val_outbreak_true, metrics.val_outbreak_prob, metrics.val_outbreak_pred = yt, yp, yb
        metrics.val_prob_thresholds_per_step = prob_thr_used
        if len(np.unique(yt)) >= 2 and len(np.unique(yp)) > 1:
            try:
                metrics.auroc_ee = float(roc_auc_score(yt, yp))
                metrics.auprc_ee = float(average_precision_score(yt, yp))
            except Exception:
                pass
        try:
            metrics.f1_ee = float(sklearn_f1_score(yt, yb, zero_division=0))
        except Exception:
            pass
        if len(np.unique(yt)) == 2:
            try:
                tn, fp, fn, tp = confusion_matrix(yt, yb, labels=[0, 1]).ravel()
                metrics.sensitivity_ee = float(tp) / max(tp + fn, 1)
                metrics.specificity_ee = float(tn) / max(tn + fp, 1)
                metrics.ppv_ee = float(tp) / max(tp + fp, 1)
                metrics.npv_ee = float(tn) / max(tn + fn, 1)
            except Exception:
                pass
        metrics.is_valid = metrics.n_validation >= 5 and metrics.rmse is not None
        metrics.ensembler_t1 = ens
        if metrics.is_valid:
            logger.info(f"[{mdro_key}] SOLVAR validated — AUROC={metrics.auroc_ee}, "
                        f"RMSE={metrics.rmse:.2f}, Sens={metrics.sensitivity_ee}, "
                        f"Spec={metrics.specificity_ee}")
        return metrics

    # ------------------------------------------------ prospective probabilities
    def _compute_prospective_solvar_probabilities(self, feat_df, feature_cols, target_col,
                                                  incident_cases, colonization_pressure,
                                                  horizon=3, ee_metrics=None):
        if not HAS_SKLEARN:
            return None
        from sklearn.preprocessing import StandardScaler
        n = len(feat_df)
        if n < max(self.config.ML_MIN_DATA_POINTS, 20) or horizon < 1:
            return None
        try:
            X_all = feat_df[feature_cols].values
            names = list(feature_cols)
            y_cases = np.asarray(incident_cases, dtype=float)
            y_beta = np.maximum(feat_df[target_col].values.astype(float), 0.0)
            cp = np.asarray(colonization_pressure, dtype=float)

            ob_thr = self._compute_dynamic_outbreak_threshold(
                y_cases, z_score=self.config.OUTBREAK_Z_SCORE,
                rolling_window=self.config.OUTBREAK_ROLLING_WINDOW,
                min_floor=self.config.OUTBREAK_MIN_FLOOR)
            y_bin = (y_cases >= ob_thr).astype(int)
            base_rate = float(np.mean(y_bin)) if len(y_bin) else 0.0

            tr_mean = float(np.mean(y_cases))
            tr_var = float(np.var(y_cases, ddof=1)) if len(y_cases) > 1 else tr_mean
            tr_odi = tr_var / max(tr_mean, 0.01)
            cap = 4 if tr_odi < 3.0 else 6 if tr_odi < 6.0 else self.config.ML_ABSOLUTE_MAX_FEATURES
            max_feat = min(max(int(n * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3), cap)

            X_sel = X_all
            if X_sel.shape[1] > max_feat or X_sel.shape[1] > 5:
                try:
                    keep, sel = self._select_features_lasso(X_sel, y_beta, names, max_feat,
                                                            min_features=min(3, max_feat))
                    X_sel, names = X_sel[:, keep], list(sel)
                except Exception:
                    pass
            try:
                kc, _, _ = self._get_correlation_pruned_indices(
                    X_sel, y_beta, names, self.config.ML_CORRELATION_PRUNE_THRESHOLD)
                X_sel = X_sel[:, kc]
            except Exception:
                pass

            scaler = StandardScaler()
            X_sc = scaler.fit_transform(X_sel)
            X_last = X_sc[-1:]

            cp_safe = np.maximum(cp, 1.0)
            cp_last, cp_naive_scale = float(cp_safe[-1]), max(float(np.mean(cp_safe)), 1.0)
            idx = np.arange(n, dtype=float)
            hl = max(n * self.config.ML_DECAY_HALF_LIFE_RATIO, 1.0)
            w_time = 0.5 ** ((n - 1 - idx) / hl)
            w_time *= len(w_time) / max(np.sum(w_time), 1e-8)
            weights = cp_safe * w_time
            naive_beta = (float(np.average(y_beta, weights=weights))
                          if np.sum(weights) > 0 else float(np.mean(y_beta)))

            w_feat, oos_beta = 0.5, np.full(n, naive_beta)
            try:
                oos = np.full(n, np.nan)
                n_cv = min(3, max(2, n // 10))
                for tri, tei in TimeSeriesSplit(n_splits=n_cv).split(X_sc):
                    if len(tri) < self.MIN_NONZERO_REGRESSOR:
                        continue
                    pf = self._fit_hurdle_predict_fn(X_sc[tri], y_beta[tri], weights[tri],
                                                     self.H_N_EST, self.H_MAX_DEPTH, self.H_LR)
                    oos[tei] = np.maximum(pf(X_sc[tei]), 0.0)
                insample = np.maximum(self._fit_hurdle_predict_fn(
                    X_sc, y_beta, weights, self.H_N_EST, self.H_MAX_DEPTH, self.H_LR)(X_sc), 0.0)
                nan_m = ~np.isfinite(oos)
                oos[nan_m] = insample[nan_m]
                oos_beta = oos
                mse_f = float(np.mean((oos - y_beta) ** 2)) + 1e-8
                mse_n = float(np.mean((naive_beta - y_beta) ** 2)) + 1e-8
                w_feat = float(np.clip(mse_n / (mse_f + mse_n), 0.05, 0.95))
            except Exception:
                pass

            cp_lag = np.roll(cp_safe, 1); cp_lag[0] = cp_safe[0]
            y_lag1 = np.roll(y_cases, 1); y_lag1[0] = 0.0
            ee = MLEndemicEpidemicModel()
            ee.optimization_upper_bound = self.config.EE_LAMBDA_UPPER_BOUND
            ee.fit(oos_beta * cp_lag, y_cases, y_lag1)
            ee_nv = MLEndemicEpidemicModel()
            ee_nv.optimization_upper_bound = self.config.EE_LAMBDA_UPPER_BOUND
            ee_nv.fit(np.full(n, naive_beta) * cp_naive_scale, y_cases, y_lag1)

            def _get_ens(j):
                attr = {0: "ensembler_t1", 1: "ensembler_t2", 2: "ensembler_t3"}.get(j)
                e = getattr(ee_metrics, attr, None) if (attr and ee_metrics is not None) else None
                if e is not None:
                    return e
                return OnlineExpertEnsembler(
                    3, eta=self.config.SOLVAR_HEDGE_AUROC_ETA,
                    brier_eta=self.config.SOLVAR_HEDGE_BRIER_ETA,
                    min_weight=self.config.SOLVAR_HEDGE_MIN_WEIGHT,
                    min_class_count=self.config.SOLVAR_HEDGE_MIN_CLASS_COUNT,
                    brier_blend_init=self.config.SOLVAR_HEDGE_BRIER_BLEND_INIT,
                    brier_blend_min=self.config.SOLVAR_HEDGE_BRIER_BLEND_MIN)

            p_ml_l, p_mlee_l, p_ee_l, p_sv_l, exp_l = [], [], [], [], []
            y_lag_feat = y_lag_naive = float(y_cases[-1])

            for j in range(horizon):
                h = j + 1
                p_ml_j = None
                try:
                    if n - h >= 8:
                        _p, _ptr, _ = self._fit_direct_binary_classifier(
                            X_sc[: n - h], y_bin[h: n], weights[: n - h], X_last, tr_odi)
                        p_ml_j = _p if _ptr is not None else None
                except Exception:
                    p_ml_j = None
                try:
                    if n - h >= 8:
                        pfn = self._fit_hurdle_predict_fn(X_sc[: n - h], y_beta[h: n],
                                                          weights[: n - h],
                                                          self.H_N_EST, self.H_MAX_DEPTH, self.H_LR)
                        beta_hat = max(w_feat * float(pfn(X_last)[0]) + (1 - w_feat) * naive_beta, 0.0)
                    else:
                        beta_hat = naive_beta
                except Exception:
                    beta_hat = naive_beta
                pred_f = ee.predict(beta_hat * max(cp_last, 1.0), y_lag_feat, ob_thr)
                p_mlee = float(np.clip(pred_f["prob_outbreak"], 1e-3, 1 - 1e-3))
                exp_cases = float(max(pred_f["expected_cases"], 0.0))
                pred_n = ee_nv.predict(naive_beta * cp_naive_scale, y_lag_naive, ob_thr)
                p_ee = float(np.clip(pred_n["prob_outbreak"], 1e-3, 1 - 1e-3))
                if p_ml_j is None:
                    p_ml_j = p_ee
                p_ml_j = float(np.clip(p_ml_j, 1e-3, 1 - 1e-3))

                p_sv = float(_get_ens(j).combine(np.array([p_ml_j, p_mlee, p_ee])))
                p_ml_l.append(p_ml_j); p_mlee_l.append(p_mlee); p_ee_l.append(p_ee)
                p_sv_l.append(p_sv); exp_l.append(exp_cases)
                y_lag_feat = exp_cases
                y_lag_naive = float(max(pred_n["expected_cases"], 0.0))

            if ee_metrics is not None and getattr(ee_metrics, "val_prob_thresholds_per_step", None):
                decision_thr = float(ee_metrics.val_prob_thresholds_per_step[-1])
            elif ee_metrics is not None and ee_metrics.calibrated_threshold_ee is not None:
                decision_thr = float(ee_metrics.calibrated_threshold_ee)
            else:
                decision_thr = float(np.clip(base_rate * 1.25, 0.12, 0.45))

            return {"p_ml": p_ml_l, "p_ml_ee": p_mlee_l, "p_ee": p_ee_l,
                    "p_solvar": p_sv_l, "expected_cases": exp_l,
                    "decision_threshold": decision_thr,
                    "outbreak_threshold": float(ob_thr), "base_rate": base_rate,
                    "lambda_used": float(ee.lambda_), "alpha_used": float(ee.alpha_)}
        except Exception as e:
            logger.debug(f"Prospective SOLVAR probabilities failed: {e}")
            return None

    # ------------------------------------------------ main entry
    def run(self, time_series, indicators, forecast_periods) -> Dict[str, Any]:
        if not HAS_SKLEARN:
            logger.warning("sklearn unavailable — skipping ML pipeline.")
            return {}
        ml_forecasts: Dict[str, np.ndarray] = {}
        ee_forecasts: Dict[str, np.ndarray] = {}
        feature_importances: Dict[str, pd.DataFrame] = {}
        shap_explanations: Dict[str, Optional[str]] = {}
        quantile_forecasts: Dict[str, Dict[str, np.ndarray]] = {}
        ee_evaluation_all: Dict[str, EEEvaluationMetrics] = {}
        solvar_prob_forecasts: Dict[str, Dict[str, Any]] = {}

        for mdro_key, ts in time_series.items():
            if mdro_key.startswith("_"):
                continue
            ind = indicators.get(mdro_key, {})
            if ind.get("is_sparse", True):
                logger.debug(f"{mdro_key}: sparse — skipping ML.")
                continue

            cp = ind.get("colonization_pressure")
            if cp is None:
                incident = (ts["incident_cases"].values.astype(float)
                            if "incident_cases" in ts.columns else ts["count"].values.astype(float))
                if len(incident) < self.config.ML_MIN_DATA_POINTS:
                    continue
                cp = np.maximum(pd.Series(incident).rolling(7, min_periods=1).sum().values, 1.0)
                ts_feat = ts.copy()
                ts_feat["incident_cases"] = incident
                ts_feat["colonization_pressure"] = cp
                ts_feat["exposed_wards"] = np.ones(len(incident))
            else:
                ts_feat = ts.copy()
                if "incident_cases" not in ts_feat.columns:
                    ts_feat["incident_cases"] = ind["raw"]
                if "colonization_pressure" not in ts_feat.columns:
                    ts_feat["colonization_pressure"] = cp
                if "exposed_wards" not in ts_feat.columns:
                    ts_feat["exposed_wards"] = ind.get("exposed_wards", np.ones(len(ts_feat)))

            if len(ts_feat) < self.config.ML_MIN_DATA_POINTS:
                continue
            feat_df, target_col = self._build_feature_matrix(ts_feat, mdro_key)
            feat_df = feat_df.replace([np.inf, -np.inf], np.nan).dropna()
            if len(feat_df) < self.config.ML_MIN_DATA_POINTS:
                continue

            exclude = {"date", "incident_cases", "colonization_pressure",
                       "count", "beta_t", "exposed_wards", "mean_los"}
            feature_cols = [c for c in feat_df.columns if c not in exclude]
            X = feat_df[feature_cols].values
            beta_t_arr = np.maximum(feat_df[target_col].values.astype(float), 0.0)
            feature_names = list(feature_cols)
            original_feature_cols = list(feature_cols)

            if np.max(beta_t_arr) == 0 or np.std(beta_t_arr) < 0.01:
                logger.info(f"{mdro_key}: β_t degenerate — skipping ML.")
                continue

            ic_arr = feat_df["incident_cases"].values.astype(float)
            cp_arr = feat_df["colonization_pressure"].values.astype(float)

            odi = float(np.var(ic_arr, ddof=1) / max(np.mean(ic_arr), 0.01))
            cap = 4 if odi < 3.0 else 6 if odi < 6.0 else self.config.ML_ABSOLUTE_MAX_FEATURES
            max_features = min(max(int(len(X) * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3), cap)
            if X.shape[1] > max_features or X.shape[1] > 5:
                try:
                    keep_idx, feature_names = self._select_features_lasso(X, beta_t_arr, feature_names, max_features)
                    X = X[:, keep_idx]
                    feature_cols = list(feature_names)
                    logger.info(f"{mdro_key}: Lasso kept {len(feature_names)} features: {feature_names}")
                except Exception:
                    pass
            try:
                kc, feature_names, dropped = self._get_correlation_pruned_indices(
                    X, beta_t_arr, feature_names, self.config.ML_CORRELATION_PRUNE_THRESHOLD)
                if dropped:
                    X = X[:, kc]
                    feature_cols = list(feature_names)
            except Exception:
                pass

            X_last = X[-1]
            try:
                q_preds, h1_model = self._train_multistep_hurdle_models(
                    X=X, beta_t=beta_t_arr, X_last=X_last,
                    forecast_periods=forecast_periods, colonization_pressure=cp_arr)
            except Exception as e:
                logger.warning(f"{mdro_key}: multi-step hurdle failed: {e}")
                continue

            cp_last_safe = max(float(cp[-1]) if cp is not None else 1.0, 1.0)
            q_case_fc = {k: np.maximum(v * cp_last_safe, 0.0) for k, v in q_preds.items()}
            quantile_forecasts[mdro_key] = q_case_fc
            ml_fc = q_case_fc.get("q50", np.zeros(forecast_periods))
            ml_forecasts[mdro_key] = ml_fc

            try:
                full_beta = np.maximum(h1_model.predict(X) if h1_model else beta_t_arr, 0.0)
                cp_lag_full = np.roll(np.maximum(cp_arr, 1.0), 1)
                cp_lag_full[0] = max(cp_arr[0], 1.0)
                y_lag1_full = np.roll(ic_arr, shift=1); y_lag1_full[0] = 0
                ee_model = MLEndemicEpidemicModel()
                ee_model.fit(full_beta * cp_lag_full, ic_arr, y_lag1_full)
                ee_forecasts[mdro_key] = self.ee_forecast(ml_fc, ic_arr[-1],
                                                          ee_model.lambda_, forecast_periods)
            except Exception:
                ee_forecasts[mdro_key] = ml_fc.copy()

            if h1_model is not None:
                inner = self._extract_estimator(h1_model)
                shap_fi = self.compute_shap_importance(inner, X, feature_names)
                if shap_fi is not None:
                    feature_importances[mdro_key] = shap_fi
                    shap_explanations[mdro_key] = self.generate_shap_explanation(
                        inner, X_last, feature_names, top_k=3)
                elif hasattr(inner, "feature_importances_"):
                    feature_importances[mdro_key] = pd.DataFrame({
                        "feature": feature_names, "importance": inner.feature_importances_
                    }).sort_values("importance", ascending=False)
                    shap_explanations[mdro_key] = None
                else:
                    shap_explanations[mdro_key] = None
            else:
                shap_explanations[mdro_key] = None

            try:
                ee_eval = self._walk_forward_ee_evaluate(
                    feat_df=feat_df, feature_cols=original_feature_cols,
                    target_col=target_col, incident_cases=ic_arr,
                    colonization_pressure=cp_arr, mdro_key=mdro_key)
                ee_evaluation_all[mdro_key] = ee_eval
            except Exception as e:
                logger.debug(f"{mdro_key}: EE evaluation failed: {e}")
                ee_evaluation_all[mdro_key] = EEEvaluationMetrics()

            try:
                sp = self._compute_prospective_solvar_probabilities(
                    feat_df=feat_df, feature_cols=original_feature_cols,
                    target_col=target_col, incident_cases=ic_arr,
                    colonization_pressure=cp_arr,
                    horizon=3 if self.config.INCLUDE_MULTIHORIZON else 1,
                    ee_metrics=ee_evaluation_all.get(mdro_key))
                if sp is not None:
                    solvar_prob_forecasts[mdro_key] = sp
            except Exception as e:
                logger.debug(f"{mdro_key}: prospective probabilities failed: {e}")

        anomaly_scores = anomaly_mask = None
        try:
            combined_cols = []
            min_len = min((len(t) for t in time_series.values() if not isinstance(t, str)), default=0)
            if min_len >= 10:
                for mk, t in time_series.items():
                    if mk.startswith("_"):
                        continue
                    col = "incident_cases" if "incident_cases" in t.columns else "count"
                    combined_cols.append(t[col].values[-min_len:].astype(float))
                if combined_cols:
                    X_anom = np.column_stack(combined_cols)
                    iso = IsolationForest(contamination=self.config.ANOMALY_CONTAMINATION, random_state=42)
                    preds = iso.fit_predict(X_anom)
                    anomaly_scores = iso.decision_function(X_anom)
                    anomaly_mask = preds == -1
        except Exception as e:
            logger.debug(f"Anomaly detection failed: {e}")

        return {"ml_forecasts": ml_forecasts, "ee_forecasts": ee_forecasts,
                "feature_importances": feature_importances,
                "shap_explanations": shap_explanations,
                "quantile_forecasts": quantile_forecasts,
                "ee_evaluation": ee_evaluation_all,
                "solvar_prob_forecasts": solvar_prob_forecasts,
                "anomaly_scores": anomaly_scores, "anomaly_mask": anomaly_mask}


# ---------------------------------------------------------------- forecaster
class MDROForecaster:
    def __init__(self, config: DashboardConfig):
        self.config = config
        self.identifier = MDROCaseIdentifier(config)
        self.engine = TimeSeriesEngine()
        self.ml_pipeline = SOLVARPipeline(config)
        self._mdro_cases: Optional[pd.DataFrame] = None
        self._cases_cache_hash: Optional[str] = None
        self._colonization_data: Dict[str, pd.DataFrame] = {}
        self._time_series: Dict[str, pd.DataFrame] = {}
        self._indicators: Dict[str, Dict[str, Any]] = {}
        self._alerts: List[MDROAlert] = []
        self._incomplete_period_info: Dict[str, Dict[str, Any]] = {}
        self._ml_results: Optional[Dict[str, Any]] = None
        self._max_data_date: pd.Timestamp = pd.Timestamp.now().normalize()

    @staticmethod
    def _hash_dataframe(df: pd.DataFrame) -> str:
        sample = ""
        if len(df) > 0:
            n = min(len(df), 200)
            sample = df.iloc[::max(1, len(df) // n)].to_csv(index=False, header=False)
        return hashlib.md5(f"{len(df)}_{df.shape[1]}_{sample}".encode()).hexdigest()

    def load_data(self, df: pd.DataFrame) -> int:
        data_hash = self._hash_dataframe(df)
        if data_hash == self._cases_cache_hash and self._mdro_cases is not None:
            logger.info("Using cached MDRO case identification.")
            return len(self._mdro_cases)
        self._mdro_cases = self.identifier.identify(df)
        self._cases_cache_hash = data_hash
        self._ml_results = None
        if "RptReadyDate" in df.columns:
            parsed = pd.to_datetime(df["RptReadyDate"], errors="coerce").dropna()
            self._max_data_date = (parsed.max().normalize() if not parsed.empty
                                   else pd.Timestamp.now().normalize())
        else:
            self._max_data_date = pd.Timestamp.now().normalize()
        logger.info(f"Identified {len(self._mdro_cases)} MDRO cases "
                    f"({int(self._mdro_cases['is_incident'].sum())} incident).")
        return len(self._mdro_cases)

    @staticmethod
    def _is_period_incomplete(period_end: pd.Timestamp, freq: str,
                              reference_date: Optional[pd.Timestamp] = None) -> bool:
        now = reference_date if reference_date is not None else pd.Timestamp.now().normalize()
        pe = pd.Timestamp(period_end).normalize()
        if freq.startswith("D"):
            return pe >= now
        if freq.startswith("W"):
            return (pe - pd.Timedelta(days=6)) <= now <= pe
        if freq.startswith("M"):
            nm = (pd.Timestamp(year=pe.year + 1, month=1, day=1) if pe.month == 12
                  else pd.Timestamp(year=pe.year, month=pe.month + 1, day=1))
            return pe <= now < nm
        return False

    def aggregate(self, aggregation="daily", lookback_days=None, ward_filter=None):
        lookback = lookback_days or self.config.LOOKBACK_DAYS
        if self._mdro_cases is None or self._mdro_cases.empty:
            self._time_series, self._incomplete_period_info, self._colonization_data = {}, {}, {}
            return
        df = self._mdro_cases.copy()
        cutoff = self._max_data_date - timedelta(days=lookback)
        df = df[df["date"] >= cutoff]
        if ward_filter and ward_filter != "All":
            df = df[df["ward"] == ward_filter]
        freq = {"daily": "D", "weekly": "W-MON", "monthly": "MS"}.get(aggregation, "W-MON")

        self._colonization_data = MDROCaseIdentifier.compute_colonization_pressure(
            df, freq=freq, window_days=int(self.config.CP_WINDOW_DAYS),
            ward_filter=None, max_date=self._max_data_date)
        self._time_series, self._incomplete_period_info = {}, {}

        for mdro_key in MDRO_REGISTRY:
            incidents = df[(df["mdro_type"] == mdro_key) & (df["is_incident"])]
            if incidents.empty:
                ts = pd.DataFrame({"date": pd.date_range(cutoff, self._max_data_date, freq=freq),
                                   "count": 0})
            else:
                ts = incidents.set_index("date").resample(freq).size().reset_index(name="count")
                range_end = max(pd.Timestamp(self._max_data_date), pd.Timestamp(ts["date"].max()))
                full_idx = pd.date_range(ts["date"].min(), range_end, freq=freq)
                ts = (ts.set_index("date").reindex(full_idx, fill_value=0)
                      .reset_index().rename(columns={"index": "date"}))
            ts["date"] = pd.to_datetime(ts["date"])

            cp_df = self._colonization_data.get(mdro_key)
            if cp_df is not None and not cp_df.empty:
                cp_df["date"] = pd.to_datetime(cp_df["date"])
                ts = ts.merge(cp_df[["date", "incident_cases", "colonization_pressure",
                                     "exposed_wards", "mean_los"]], on="date", how="left")
                ts["incident_cases"] = ts["incident_cases"].fillna(ts["count"])
                ts["colonization_pressure"] = ts["colonization_pressure"].fillna(0).astype(int)
                ts["exposed_wards"] = ts["exposed_wards"].fillna(0).astype(int)
                ts["mean_los"] = ts["mean_los"].ffill().bfill().fillna(14.0)
            else:
                ts["incident_cases"] = ts["count"]
                ts["colonization_pressure"] = 0
                ts["exposed_wards"] = 0
                ts["mean_los"] = 14.0

            if self.config.DROP_INCOMPLETE_PERIOD and len(ts) > 1:
                last_date = ts["date"].iloc[-1]
                if self._is_period_incomplete(last_date, freq, reference_date=self._max_data_date):
                    ip_count = int(ts["count"].iloc[-1])
                    now = self._max_data_date
                    if freq.startswith("W"):
                        ps = last_date - pd.Timedelta(days=6)
                        de, td = max((now - ps).days, 0), 7
                    elif freq.startswith("M"):
                        ps = last_date
                        nm = (pd.Timestamp(year=ps.year + 1, month=1, day=1) if ps.month == 12
                              else pd.Timestamp(year=ps.year, month=ps.month + 1, day=1))
                        de, td = max((now - ps).days, 0), (nm - ps).days
                    else:
                        de, td = 1, 1
                    self._incomplete_period_info[mdro_key] = {
                        "count": ip_count, "date": last_date, "days_elapsed": de,
                        "total_days": td, "progress": min(de / td, 1.0) if td > 0 else 0.0}
                    ts = ts.iloc[:-1].reset_index(drop=True)
            self._time_series[mdro_key] = ts

    def compute_indicators(self):
        self._indicators = {}
        for mdro_key, ts in self._time_series.items():
            data = ts["count"].values.astype(float)
            if len(data) == 0:
                continue
            cp = (ts["colonization_pressure"].values.astype(float)
                  if "colonization_pressure" in ts.columns else None)
            self._indicators[mdro_key] = self.engine.compute_all_indicators(data, self.config, cp)
            if "exposed_wards" in ts.columns:
                self._indicators[mdro_key]["exposed_wards"] = ts["exposed_wards"].values.astype(float)

    def _run_ml_pipeline(self):
        self._ml_results = None
        if not HAS_SKLEARN or not self.config.ML_ENABLED:
            return
        try:
            self._ml_results = self.ml_pipeline.run(
                time_series=self._time_series, indicators=self._indicators,
                forecast_periods=self.config.FORECAST_PERIODS)
            for mdro_key in self._indicators:
                if mdro_key.startswith("_"):
                    continue
                for src_key, dst_key in [("ml_forecasts", "ml_forecast"),
                                         ("ee_forecasts", "ee_forecast"),
                                         ("feature_importances", "feature_importance"),
                                         ("ee_evaluation", "ee_evaluation"),
                                         ("solvar_prob_forecasts", "solvar_prob_forecast")]:
                    val = self._ml_results.get(src_key, {}).get(mdro_key)
                    if val is not None:
                        self._indicators[mdro_key][dst_key] = val
            if self._ml_results.get("anomaly_mask") is not None:
                self._indicators["_global_anomaly_mask"] = self._ml_results["anomaly_mask"]
            logger.info("ML pipeline completed successfully.")
        except Exception as e:
            logger.error(f"ML pipeline failed (non-fatal): {e}", exc_info=True)
            self._ml_results = None

    def generate_alerts(self) -> List[MDROAlert]:
        self._alerts = []
        shap_dict = self._ml_results.get("shap_explanations", {}) if self._ml_results else {}
        prob_fc_dict = self._ml_results.get("solvar_prob_forecasts", {}) if self._ml_results else {}

        for mdro_key, ind in self._indicators.items():
            if mdro_key.startswith("_"):
                continue
            defn = MDRO_REGISTRY.get(mdro_key)
            if defn is None:
                continue
            prob_fc = prob_fc_dict.get(mdro_key) or ind.get("solvar_prob_forecast")
            if not prob_fc:
                continue
            p_solvar = list(prob_fc.get("p_solvar") or [])
            exp_cases = list(prob_fc.get("expected_cases") or [])
            decision_thr = prob_fc.get("decision_threshold")
            ob_cases_thr = prob_fc.get("outbreak_threshold")
            if not p_solvar or decision_thr is None:
                continue
            thr = float(decision_thr)
            shap_text = shap_dict.get(mdro_key)

            p1 = float(np.clip(p_solvar[0], 0.0, 1.0))
            if p1 >= thr:
                margin = p1 - thr
                if p1 >= self.config.ALERT_SOLVAR_CRITICAL_P or margin >= self.config.ALERT_SOLVAR_CRITICAL_MARGIN:
                    severity = "critical"
                elif p1 >= self.config.ALERT_SOLVAR_HIGH_P or margin >= self.config.ALERT_SOLVAR_HIGH_MARGIN:
                    severity = "high"
                elif margin >= self.config.ALERT_SOLVAR_MEDIUM_MARGIN:
                    severity = "medium"
                else:
                    severity = "info"
                msg = (f"Ensembled P(outbreak next period) = {p1:.2f} vs calibrated "
                       f"decision threshold {thr:.2f}")
                if ob_cases_thr is not None:
                    msg += f" (outbreak definition ≈ {ob_cases_thr:.0f} cases)"
                msg += "."
                if exp_cases:
                    msg += f" Expected cases ≈ {float(exp_cases[0]):.1f}."
                self._alerts.append(MDROAlert(
                    severity=severity, mdro_type=mdro_key,
                    title=f"{defn.display_name} — SOLVAR Outbreak Risk (Next Period)",
                    message=msg, value=p1, shap_explanation=shap_text, is_predictive=True))

            if (self.config.INCLUDE_MULTIHORIZON and len(p_solvar) >= 2 and p1 < thr):
                later = [(f"t+{j + 2}", float(np.clip(p_solvar[j], 0.0, 1.0)))
                         for j in range(1, len(p_solvar)) if p_solvar[j] >= thr]
                if later:
                    horizon_str = ", ".join(f"{h}: P = {v:.2f}" for h, v in later)
                    self._alerts.append(MDROAlert(
                        severity="info", mdro_type=mdro_key,
                        title=f"{defn.display_name} — SOLVAR Early Warning (t+2/t+3)",
                        message=(f"Outbreak probability exceeds the calibrated threshold at an "
                                 f"extended horizon ({horizon_str}; threshold {thr:.2f}). "
                                 f"Supports resource pre-planning without committing acute "
                                 f"interventions."),
                        value=max(v for _, v in later), is_predictive=True))

        anomaly_mask = self._indicators.get("_global_anomaly_mask")
        if anomaly_mask is not None and len(anomaly_mask) > 0:
            rw = min(3, len(anomaly_mask))
            ra = int(np.sum(anomaly_mask[-rw:]))
            if ra >= 2:
                self._alerts.append(MDROAlert(
                    "high", "ALL", "Multivariate Anomaly — Facility-Wide",
                    f"Isolation Forest flagged {ra}/{rw} recent periods.", float(ra)))
            elif ra == 1:
                self._alerts.append(MDROAlert(
                    "medium", "ALL", "Multivariate Anomaly — Watch",
                    "Latest period flagged as unusual across organisms.", 1.0))

        toggles = {"critical": self.config.ALERT_ENABLE_CRITICAL,
                   "high": self.config.ALERT_ENABLE_HIGH,
                   "medium": self.config.ALERT_ENABLE_MEDIUM,
                   "info": self.config.ALERT_ENABLE_INFO}
        self._alerts = [a for a in self._alerts if toggles.get(a.severity, True)]
        if not self.config.ALERT_ENABLE_PREDICTIVE:
            self._alerts = [a for a in self._alerts if not a.is_predictive]
        self._alerts.sort(
            key=lambda a: {"critical": 0, "high": 1, "medium": 2, "info": 3}.get(a.severity, 9))
        return self._alerts

    def run_pipeline(self, df: pd.DataFrame, aggregation="daily",
                     lookback_days=None, ward_filter=None) -> Dict[str, Any]:
        self.config.DEFAULT_AGGREGATION = aggregation
        self.load_data(df)
        self.aggregate(aggregation, lookback_days, ward_filter)
        self.compute_indicators()
        self._run_ml_pipeline()
        alerts = self.generate_alerts()

        summary: Dict[str, Dict] = {}
        for mdro_key, ts in self._time_series.items():
            data = ts["count"].values
            defn = MDRO_REGISTRY[mdro_key]
            ind = self._indicators.get(mdro_key, {})
            total = int(data.sum())
            cur = int(data[-1]) if len(data) > 0 else 0
            prev = int(data[-2]) if len(data) > 1 else 0
            chg = cur - prev
            ml_fc, ee_fc = ind.get("ml_forecast"), ind.get("ee_forecast")
            ee_m = ind.get("ee_evaluation")
            ee_ok = ee_m is not None and ee_m.is_valid
            summary[mdro_key] = {
                "display_name": defn.display_name, "full_name": defn.full_name,
                "total_cases": total, "current_period": cur, "previous_period": prev,
                "change": chg, "change_pct": (chg / prev * 100) if prev > 0 else 0.0,
                "color": defn.color,
                "forecast_ml": float(ml_fc[0]) if ml_fc is not None and len(ml_fc) > 0 else None,
                "forecast_ee": float(ee_fc[0]) if ee_fc is not None and len(ee_fc) > 0 else None,
                "ml_available": ml_fc is not None,
                "ee_valid": ee_ok,
                "ee_rmse": ee_m.rmse if ee_ok else None,
                "ee_auroc": ee_m.auroc_ee if ee_ok else None,
                "ee_f1": ee_m.f1_ee if ee_ok else None,
            }
        return {"summary": summary, "alerts": alerts, "time_series": self._time_series,
                "indicators": self._indicators,
                "incomplete_period_info": self._incomplete_period_info,
                "ml_results": self._ml_results, "max_data_date": self._max_data_date}

    @property
    def mdro_cases(self) -> Optional[pd.DataFrame]:
        return self._mdro_cases


# ---------------------------------------------------------------- demo data + scenarios
class DemoDataGenerator:
    """Synthetic lab-record generator + scenario injector for demonstrations."""

    WARDS = ["ICU", "HDU", "GenMed-A", "GenMed-B", "Surg-1", "Surg-2", "Oncology", "ER"]
    SPECIALTIES = ["Internal Med", "Surgery", "Oncology", "Critical Care", "Orthopaedics", "Nephrology"]
    ABX_COLUMNS = ["Oxacillin", "Cefoxitin", "Vancomycin", "Imipenem", "Meropenem",
                   "Ertapenem", "Doripenem", "Cefotaxime", "Ceftazidime", "Cefepime",
                   "Ceftriaxone", "Ciprofloxacin", "Gentamicin", "Ampicillin/Sulbactam",
                   "Piperacillin/Tazobactam", "Trimethoprim/Sulfamethoxazole"]
    BASELINE_WEEKLY_LAMBDA = {"MRSA": 2.5, "VRE": 0.9, "CRE": 1.3, "ESBL": 2.2, "MDRA": 0.7}
    BACKGROUND = [("Staphylococcus aureus", 3.0), ("Escherichia coli", 3.5),
                  ("Pseudomonas aeruginosa", 1.2), ("Enterococcus faecalis", 1.0)]

    @classmethod
    def _demographics(cls, rng, patient_id, ward):
        return {"PatientKey": patient_id, "HN": patient_id, "Ward": ward,
                "Bed": f"{ward[:2]}-{int(rng.integers(1, 30))}",
                "Sex": str(rng.choice(["M", "F"])),
                "Age": int(np.clip(rng.normal(62, 17), 18, 95)),
                "Specialty": str(rng.choice(cls.SPECIALTIES)),
                "LOS": int(np.clip(rng.gamma(3.0, 4.0), 1, 90))}

    @classmethod
    def _susceptible_row(cls, organism, date, rng, patient_id):
        ward = str(rng.choice(cls.WARDS))
        row = {c: "S" for c in cls.ABX_COLUMNS}
        row["ESBL"] = ""
        return {"RptReadyDate": date, "Organism": organism,
                **cls._demographics(rng, patient_id, ward), **row}

    @classmethod
    def _mdro_row(cls, mdro_key, date, ward, rng, patient_id):
        row = {c: "S" for c in cls.ABX_COLUMNS}
        row["ESBL"] = ""
        if mdro_key == "MRSA":
            organism = "Staphylococcus aureus"
            row["Oxacillin"] = "R"; row["Cefoxitin"] = "R"
        elif mdro_key == "VRE":
            organism = str(rng.choice(["Enterococcus faecium", "Enterococcus faecalis"],
                                      p=[0.8, 0.2]))
            row["Vancomycin"] = "R"
        elif mdro_key == "CRE":
            organism = str(rng.choice(["Klebsiella pneumoniae", "Escherichia coli",
                                       "Enterobacter cloacae"], p=[0.5, 0.35, 0.15]))
            row["Meropenem"] = "R"; row["Ertapenem"] = "R"
            if rng.random() < 0.6:
                row["Imipenem"] = "R"
        elif mdro_key == "ESBL":
            organism = str(rng.choice(["Escherichia coli", "Klebsiella pneumoniae"],
                                      p=[0.6, 0.4]))
            row["Ceftriaxone"] = "R"; row["Cefotaxime"] = "R"; row["Ceftazidime"] = "R"
            row["ESBL"] = "+"
        elif mdro_key == "MDRA":
            organism = "Acinetobacter baumannii"
            pool = ["Imipenem", "Meropenem", "Ampicillin/Sulbactam", "Ceftazidime",
                    "Ciprofloxacin", "Gentamicin", "Piperacillin/Tazobactam",
                    "Trimethoprim/Sulfamethoxazole"]
            for c in rng.choice(pool, size=int(rng.integers(3, 6)), replace=False):
                row[str(c)] = "R"
        else:
            organism = "Unknown organism"
        return {"RptReadyDate": date, "Organism": organism,
                **cls._demographics(rng, patient_id, ward), **row}

    @classmethod
    def generate(cls, days=1095, seed=42, current_date=None) -> pd.DataFrame:
        """Full synthetic lab database: ~3 years of background + baseline MDRO activity."""
        rng = np.random.default_rng(seed)
        reference = pd.Timestamp(current_date).normalize() if current_date is not None else pd.Timestamp.now().normalize()
        end = reference - pd.Timedelta(days=1)
        start = end - pd.Timedelta(days=days - 1)
        rows, pid = [], 0
        for w in range(days // 7):
            wk_start = start + pd.Timedelta(days=7 * w)
            for org, lam in cls.BACKGROUND:
                for _ in range(int(rng.poisson(lam))):
                    d = wk_start + pd.Timedelta(days=int(rng.integers(0, 7)))
                    if d <= end:
                        rows.append(cls._susceptible_row(org, d, rng, f"BG-{pid:06d}"))
                        pid += 1
            for mk, lam in cls.BASELINE_WEEKLY_LAMBDA.items():
                lam_eff = lam * (1.0 + 0.3 * np.sin(2 * np.pi * w / 52.0))
                if rng.random() < 0.04:
                    lam_eff *= 2.5  # occasional small natural cluster
                for _ in range(int(rng.poisson(max(lam_eff, 0.05)))):
                    d = wk_start + pd.Timedelta(days=int(rng.integers(0, 7)))
                    if d <= end:
                        rows.append(cls._mdro_row(mk, d, str(rng.choice(cls.WARDS)), rng,
                                                  f"MD-{mk}-{pid:06d}"))
                        pid += 1
        return pd.DataFrame(rows)

    # ---------------- scenario injectors ----------------
    @classmethod
    def _inject(cls, base_df, mdro_key, weekly_counts, ward, seed=None, prefix="SCN", current_date=None):
        rng = np.random.default_rng(seed)
        reference = pd.Timestamp(current_date).normalize() if current_date is not None else pd.Timestamp.now().normalize()
        end = reference - pd.Timedelta(days=8)  # last COMPLETE week
        available_wards = cls.WARDS
        if "Ward" in base_df.columns:
            database_wards = [str(value).strip() for value in base_df["Ward"].dropna().unique()
                              if str(value).strip() and str(value).strip().lower() != "nan"]
            if database_wards:
                available_wards = sorted(database_wards)
        n_weeks = len(weekly_counts)
        rows, pid = [], 0
        for w, count in enumerate(weekly_counts):
            wk_end = end - pd.Timedelta(days=7 * (n_weeks - 1 - w))
            wk_start = wk_end - pd.Timedelta(days=6)
            for _ in range(int(count)):
                d = wk_start + pd.Timedelta(days=int(rng.integers(0, 7)))
                w_assigned = str(rng.choice(available_wards)) if ward == "Mixed" else ward
                rows.append(cls._mdro_row(mdro_key, d, w_assigned, rng,
                                          f"{prefix}-{mdro_key}-{pid:04d}"))
                pid += 1
        out = pd.concat([base_df, pd.DataFrame(rows)], ignore_index=True)
        return out, len(rows)

    @classmethod
    def inject_acute_outbreak(cls, base_df, mdro_key, cases_per_week, n_weeks, ward, seed=None,
                              current_date=None):
        df, n = cls._inject(base_df, mdro_key, [cases_per_week] * n_weeks, ward, seed,
                            current_date=current_date)
        return df, f"{mdro_key} acute outbreak — {cases_per_week}/wk × {n_weeks} wk @ {ward} (+{n} isolates)"

    @classmethod
    def inject_slow_surge(cls, base_df, mdro_key, peak_cases_per_week, n_weeks, ward, seed=None,
                          current_date=None):
        ramp = [max(1, round(peak_cases_per_week * (w + 1) / n_weeks)) for w in range(n_weeks)]
        df, n = cls._inject(base_df, mdro_key, ramp, ward, seed, current_date=current_date)
        return df, f"{mdro_key} slow surge — ramp to {peak_cases_per_week}/wk over {n_weeks} wk @ {ward} (+{n} isolates)"

    @classmethod
    def inject_multi_mdro_spike(cls, base_df, cases_per_week, n_weeks, seed=None, current_date=None):
        df = base_df
        total = 0
        for i, mk in enumerate(["CRE", "MRSA", "VRE"]):
            df, n = cls._inject(df, mk, [max(2, cases_per_week // 2)] * n_weeks,
                                "Mixed", seed=None if seed is None else seed + i,
                                current_date=current_date)
            total += n
        return df, f"Multi-MDRO spike (CRE+MRSA+VRE) × {n_weeks} wk, mixed wards (+{total} isolates)"


# ---------------------------------------------------------------- chart renderer
class MDROChartRenderer:
    def __init__(self, config: DashboardConfig):
        self.config = config

    def _style_ax(self, ax: plt.Axes, title: str = "", integer_y: bool = True):
        ax.set_facecolor(self.config.BG_CARD)
        ax.tick_params(colors=self.config.TEXT_SECONDARY, labelsize=9, length=0, pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(True, axis="y", linestyle="-", linewidth=0.7,
                alpha=0.45, color=self.config.GRID_COLOR)
        ax.grid(False, axis="x")
        ax.set_axisbelow(True)
        if title:
            ax.set_title(title, color=self.config.TEXT_PRIMARY, fontsize=12,
                         fontweight="bold", pad=16, loc="left")
        if integer_y:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))

    @staticmethod
    def _build_extended_dates(agg_dates, ip_info, aggregation):
        if not ip_info or aggregation == "daily":
            return agg_dates, None
        last = agg_dates[-1]
        if aggregation == "monthly":
            ip_date = last + pd.DateOffset(months=1)
        elif aggregation == "weekly":
            ip_date = last + pd.Timedelta(weeks=1)
        else:
            ip_date = last + pd.Timedelta(days=1)
        ip_date = pd.Timestamp(ip_date)
        return agg_dates.append(pd.DatetimeIndex([ip_date])), ip_date

    def render_stock_chart(self, ax, dates, indicators, mdro_key,
                           incomplete_period_info=None, aggregation="daily"):
        defn = MDRO_REGISTRY.get(mdro_key)
        if not defn:
            return
        color = defn.color
        raw = indicators.get("raw", np.array([]))
        if len(raw) == 0:
            ax.text(0.5, 0.5, "No data available", color=self.config.TEXT_MUTED,
                    ha="center", va="center", fontsize=12, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — Incidence Trend")
            return

        agg_dates = pd.to_datetime(dates)
        ip = incomplete_period_info or {}
        has_ip = ip.get("count") is not None and aggregation != "daily"
        ip_count = 0.0
        if has_ip:
            ip_count = float(ip["count"])
            _, ip_date = self._build_extended_dates(agg_dates, ip, aggregation)
            ext_dates = agg_dates.append(pd.DatetimeIndex([ip_date]))
            ext_raw = np.append(raw, ip_count)
        else:
            ext_dates, ext_raw, ip_date = agg_dates, raw, None

        ax.fill_between(ext_dates, 0, ext_raw, color=color, alpha=0.15, zorder=2)
        ax.plot(ext_dates, ext_raw, color=color, linewidth=1.5, alpha=0.9, zorder=3, label="Incidence")

        if has_ip and ip_date is not None:
            ax.plot([agg_dates[-1], ip_date], [raw[-1], ip_count],
                    color=color, linewidth=1.8, alpha=0.7, linestyle="--", zorder=4)
            ax.scatter([ip_date], [ip_count], color=color, s=60, zorder=10,
                       edgecolors="white", linewidths=1.5)
            ax.annotate(f"{int(ip_count)} ({ip.get('days_elapsed', 0)}/{ip.get('total_days', 7)}d)",
                        xy=(ip_date, ip_count), xytext=(6, 8), textcoords="offset points",
                        fontsize=7, color=self.config.TEXT_PRIMARY, fontweight="bold", zorder=11,
                        bbox=dict(facecolor=self.config.BG_CARD, alpha=0.85, edgecolor=color,
                                  boxstyle="round,pad=0.25", linewidth=0.6))

        bb_up, bb_low = indicators.get("bb_upper"), indicators.get("bb_lower")
        if bb_up is not None:
            ax.fill_between(agg_dates, bb_low, bb_up, color=color, alpha=0.06, zorder=1, label="Bollinger Band")
            ax.plot(agg_dates, bb_up, color=color, linewidth=0.5, alpha=0.3, linestyle="--", zorder=2)
            ax.plot(agg_dates, bb_low, color=color, linewidth=0.5, alpha=0.3, linestyle="--", zorder=2)
        if indicators.get("sma_short") is not None:
            ax.plot(agg_dates, indicators["sma_short"], color="#38bdf8", linewidth=1.2,
                    alpha=0.8, label=f"SMA-{self.config.SMA_SHORT}", zorder=4)
        if indicators.get("sma_long") is not None:
            ax.plot(agg_dates, indicators["sma_long"], color="#fbbf24", linewidth=1.2,
                    alpha=0.8, label=f"SMA-{self.config.SMA_LONG}", zorder=4)

        ml_fc, ee_fc = indicators.get("ml_forecast"), indicators.get("ee_forecast")
        n_fc = len(ml_fc) if ml_fc is not None else (len(ee_fc) if ee_fc is not None else 0)
        fc_dates = None
        if n_fc > 0:
            anchor = ip_date if ip_date is not None else agg_dates[-1]
            if aggregation == "monthly":
                fc_dates = pd.DatetimeIndex([anchor + pd.DateOffset(months=i + 1) for i in range(n_fc)])
            elif aggregation == "weekly":
                fc_dates = pd.DatetimeIndex([anchor + pd.Timedelta(weeks=i + 1) for i in range(n_fc)])
            else:
                fc_dates = pd.DatetimeIndex([anchor + pd.Timedelta(days=i + 1) for i in range(n_fc)])
            bridge_date = anchor
            bridge_val = ip_count if has_ip else float(raw[-1])
            if ml_fc is not None and len(ml_fc) > 0:
                ml_n = min(len(ml_fc), len(fc_dates))
                d_ml = pd.DatetimeIndex([bridge_date]).append(fc_dates[:ml_n])
                ax.plot(d_ml, np.concatenate([[bridge_val], ml_fc[:ml_n]]),
                        color="#a78bfa", linewidth=1.5, alpha=0.7, linestyle="--",
                        zorder=7, label="ML Only Forecast")
            if ee_fc is not None and len(ee_fc) > 0:
                ee_n = min(len(ee_fc), len(fc_dates))
                d_ee = pd.DatetimeIndex([bridge_date]).append(fc_dates[:ee_n])
                ax.plot(d_ee, np.concatenate([[bridge_val], ee_fc[:ee_n]]),
                        color="#22d3ee", linewidth=2.5, alpha=0.95, linestyle="-",
                        zorder=8, label="SOLVAR Forecast")
            trans = blended_transform_factory(ax.transData, ax.transAxes)
            if has_ip and ip_date is not None:
                ax.axvline(x=ip_date, color=self.config.TEXT_MUTED, linewidth=0.8, linestyle=":", alpha=0.4)
                ax.text(ip_date, 0.97, " NOW", transform=trans, color=self.config.TEXT_MUTED,
                        fontsize=6, fontstyle="italic", va="top", ha="left")
                ax.text(fc_dates[0], 0.97, "FORECAST →", transform=trans,
                        color=self.config.TEXT_MUTED, fontsize=7, fontstyle="italic", va="top")
            else:
                fc_sep = fc_dates[0] - pd.Timedelta(days=2)
                ax.axvline(x=fc_sep, color=self.config.TEXT_MUTED, linewidth=1, linestyle=":", alpha=0.5)
                ax.text(fc_dates[0], 0.95, "FORECAST →", transform=trans,
                        color=self.config.TEXT_MUTED, fontsize=7, fontstyle="italic", va="top")

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, loc="upper left", facecolor=self.config.BG_CARD,
                  edgecolor=self.config.GRID_COLOR, labelcolor=self.config.TEXT_SECONDARY, ncol=2)
        ml_tag = "  ⚡ SOLVAR" if ee_fc is not None else ""
        self._style_ax(ax, f"{defn.display_name} — Incidence Trend & Forecast{ml_tag}")

        all_dates = ext_dates.append(fc_dates) if n_fc > 0 else ext_dates
        tick_step = max(1, len(all_dates) // 12)
        tick_positions = [all_dates[i] for i in range(0, len(all_dates), tick_step)]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([pd.Timestamp(d).strftime("%d/%m") for d in tick_positions],
                           rotation=45, ha="right", fontsize=8)

    def render_ward_heatmap(self, ax, mdro_cases, mdro_key, aggregation="daily", max_data_date=None):
        defn = MDRO_REGISTRY.get(mdro_key)
        if defn is None:
            return
        df = mdro_cases[mdro_cases["mdro_type"] == mdro_key].copy()
        if df.empty:
            ax.text(0.5, 0.5, f"No {defn.display_name} data for heatmap",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=12, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")
            return
        reference_date = pd.Timestamp(max_data_date if max_data_date is not None else df["date"].max())
        df = df[df["date"] >= reference_date - pd.DateOffset(months=3)]
        if df.empty:
            ax.text(0.5, 0.5, f"No {defn.display_name} cases in the past 3 months",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=12, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")
            return
        df["period"] = df["date"].dt.to_period({"daily": "D", "weekly": "W", "monthly": "M"}.get(aggregation, "W"))
        pivot = df.groupby(["ward", "period"]).size().unstack(fill_value=0)
        if pivot.empty:
            self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")
            return
        ward_totals = pivot.sum(axis=1).sort_values(ascending=False)
        top_wards = ward_totals.head(12).index
        pivot = pivot.loc[ward_totals.loc[top_wards].index]
        cmap = LinearSegmentedColormap.from_list(
            "mdro_cmap", [self.config.BG_SECONDARY, defn.color_dark, defn.color, defn.glow])
        ax.imshow(pivot.values, aspect="auto", cmap=cmap, interpolation="nearest")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=7, color=self.config.TEXT_SECONDARY)
        n_cols = len(pivot.columns)
        step = max(1, n_cols // 10)
        positions = list(range(0, n_cols, step))
        labels = [str(pivot.columns[i])[-10:] for i in positions if i < n_cols]
        ax.set_xticks(positions[: len(labels)])
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7, color=self.config.TEXT_SECONDARY)
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                val = pivot.iloc[i, j]
                if val > 0:
                    ax.text(j, i, str(int(val)), ha="center", va="center",
                            fontsize=6, color="white", fontweight="bold")
        self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)", integer_y=False)

    def render_feature_importance_panel(self, ax, indicators, mdro_key):
        defn = MDRO_REGISTRY.get(mdro_key)
        if not defn:
            self._style_ax(ax, "Feature Importance")
            return
        feat_imp = indicators.get("feature_importance")
        if feat_imp is None or feat_imp.empty:
            ax.text(0.5, 0.5, "ML model not trained\n(need ≥20 data points)",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=10, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — ML Feature Importance")
            return
        top = feat_imp.head(8).iloc[::-1]
        y_pos = np.arange(len(top))
        display_names = [str(f).strip() for f in top["feature"]]
        bar_colors = []
        for fname in display_names:
            if fname.startswith("lag_"):
                bar_colors.append("#38bdf8")
            elif fname.startswith("roll_"):
                bar_colors.append("#22c55e")
            elif fname.startswith("diff_") or fname in ["cp_change", "ratio_short_long"]:
                bar_colors.append("#f59e0b")
            elif fname.endswith("_sin") or fname.endswith("_cos"):
                bar_colors.append("#ec4899")
            else:
                bar_colors.append("#94a3b8")
        ax.barh(y_pos, top["importance"].values, color=bar_colors, alpha=0.8,
                height=0.6, zorder=3, tick_label=display_names)
        ax.tick_params(axis='y', labelsize=7, colors=self.config.TEXT_SECONDARY)
        ax.set_xlabel("Mean |SHAP| value", fontsize=8, color=self.config.TEXT_SECONDARY)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(facecolor="#38bdf8", alpha=0.8, label="Autoregressive"),
                           Patch(facecolor="#ec4899", alpha=0.8, label="Calendar harmonic"),
                           Patch(facecolor="#f59e0b", alpha=0.8, label="Momentum"),
                           Patch(facecolor="#22c55e", alpha=0.8, label="Rolling stat")],
                  fontsize=7, loc="lower right", facecolor=self.config.BG_CARD,
                  edgecolor=self.config.GRID_COLOR, labelcolor=self.config.TEXT_SECONDARY)
        self._style_ax(ax, f"{defn.display_name} — ML Feature Importance (SHAP)", integer_y=False)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(display_names, fontsize=7, color=self.config.TEXT_SECONDARY)

    def render_ward_burden(self, ax, mdro_cases, mdro_key, max_data_date=None):
        defn = MDRO_REGISTRY.get(mdro_key)
        if defn is None:
            return
        df = mdro_cases[mdro_cases["mdro_type"] == mdro_key].copy()
        if "is_incident" in df.columns:
            df = df[df["is_incident"]]
        reference_date = pd.Timestamp(max_data_date if max_data_date is not None else df["date"].max())
        df = df[df["date"] >= reference_date - pd.Timedelta(days=28)]
        if df.empty:
            ax.text(0.5, 0.5, "No incident cases in the recent 28-day window",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=11, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — Ward Burden (28 Days)")
            return
        wards = df["ward"].fillna("Unspecified").astype(str).replace("", "Unspecified")
        burden = wards.value_counts().head(10).sort_values()
        positions = np.arange(len(burden))
        ax.barh(positions, burden.values, color=defn.color, alpha=0.85, height=0.62)
        ax.set_yticks(positions)
        ax.set_yticklabels(burden.index, fontsize=9, color=self.config.TEXT_SECONDARY)
        ax.set_xlim(0, max(float(burden.max()) * 1.2, 1.0))
        for pos, value in zip(positions, burden.values):
            ax.text(value, pos, f"  {int(value)}", va="center", ha="left",
                    fontsize=9, color=self.config.TEXT_PRIMARY, fontweight="bold")
        ax.set_xlabel("Incident cases · recent 28 days", fontsize=9,
                      color=self.config.TEXT_SECONDARY, labelpad=10)
        self._style_ax(ax, f"{defn.display_name} — Ward Burden Ranking", integer_y=False)

    def render_outbreak_risk(self, ax, indicators, mdro_key):
        defn = MDRO_REGISTRY.get(mdro_key)
        forecast = indicators.get("solvar_prob_forecast")
        probabilities = list(forecast.get("p_solvar", [])) if forecast else []
        if not probabilities:
            ax.text(0.5, 0.5, "Prospective risk unavailable\n(insufficient or sparse data)",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=11, transform=ax.transAxes)
            self._style_ax(ax, "Prospective Outbreak Risk", integer_y=False)
            return
        threshold = float(forecast.get("decision_threshold", 0.5))
        labels = [f"t+{i + 1}" for i in range(len(probabilities))]
        colors = ["#fb7185" if p >= threshold else "#2dd4bf" for p in probabilities]
        bars = ax.bar(labels, probabilities, color=colors, width=0.52, alpha=0.9, zorder=3)
        ax.axhline(threshold, color="#fbbf24", linewidth=1.4, linestyle="--",
                   label=f"Decision threshold {threshold:.2f}", zorder=4)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("P(outbreak)", fontsize=9, color=self.config.TEXT_SECONDARY)
        for bar, probability in zip(bars, probabilities):
            ax.text(bar.get_x() + bar.get_width() / 2, min(probability + 0.04, 0.98),
                    f"{probability:.0%}", ha="center", va="bottom", fontsize=11,
                    color=self.config.TEXT_PRIMARY, fontweight="bold")
        ax.legend(fontsize=8, loc="upper left", frameon=False,
                  labelcolor=self.config.TEXT_SECONDARY)
        self._style_ax(ax, f"{defn.display_name} — Prospective Outbreak Risk", integer_y=False)

    def render_colonization_pressure(self, ax, time_series, mdro_key):
        if time_series is None or time_series.empty or "colonization_pressure" not in time_series:
            ax.text(0.5, 0.5, "Colonization-pressure data unavailable",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=11, transform=ax.transAxes)
            self._style_ax(ax, "Colonization Pressure & Exposed Wards")
            return
        view = time_series.tail(26).copy()
        dates = pd.to_datetime(view["date"])
        pressure = view["colonization_pressure"].astype(float)
        smooth_pressure = pressure.rolling(4, min_periods=1).mean()
        exposed = view.get("exposed_wards", pd.Series(0, index=view.index)).astype(float)
        if pressure.empty or float(pressure.max()) <= 0:
            ax.text(0.5, 0.5, "No colonization pressure recorded",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=11, transform=ax.transAxes)
        else:
            ax.fill_between(dates, 0, pressure, color="#2dd4bf", alpha=0.05, zorder=1)
            ax.plot(dates, pressure, color="#2dd4bf", linewidth=0.7, alpha=0.25, zorder=2)
            ax.plot(dates, smooth_pressure, color="#2dd4bf", linewidth=2.1,
                    label="Pressure · 4-period mean", zorder=3)
            ax.step(dates, exposed, color="#fbbf24", linewidth=1.3, alpha=0.85,
                    where="mid", label="Exposed wards", zorder=4)
            ax.legend(fontsize=8, loc="upper left", frameon=False,
                      labelcolor=self.config.TEXT_SECONDARY)
        ax.set_ylim(bottom=0)
        self._style_ax(ax, "Colonization Pressure & Exposure · Recent 26 Periods")

    def render_expected_cases(self, ax, indicators, mdro_key):
        forecast = indicators.get("solvar_prob_forecast")
        expected = list(forecast.get("expected_cases", [])) if forecast else []
        if not expected:
            ax.text(0.5, 0.5, "Expected-case forecast unavailable",
                    color=self.config.TEXT_MUTED, ha="center", va="center",
                    fontsize=11, transform=ax.transAxes)
        else:
            labels = [f"t+{index + 1}" for index in range(len(expected))]
            bars = ax.bar(labels, expected, color="#60a5fa", alpha=0.8, width=0.52, zorder=3)
            for bar, value in zip(bars, expected):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}",
                        ha="center", va="bottom", fontsize=10,
                        color=self.config.TEXT_PRIMARY, fontweight="bold")
            ax.set_ylim(0, max(expected) * 1.25 if max(expected) > 0 else 1)
            ax.set_ylabel("Expected cases", fontsize=9, color=self.config.TEXT_SECONDARY)
        self._style_ax(ax, "Expected Incident Cases", integer_y=False)

    def render_ward_intelligence(self, mdro_key, mdro_cases, aggregation="daily", max_data_date=None):
        fig = plt.figure(figsize=(16, 8), dpi=100)
        fig.patch.set_facecolor(self.config.BG_PRIMARY)
        gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.55, 1], wspace=0.30,
                               left=0.09, right=0.98, top=0.87, bottom=0.17)
        ax_heat = fig.add_subplot(gs[0, 0])
        self.render_ward_heatmap(ax_heat, mdro_cases, mdro_key, aggregation, max_data_date)
        ax_burden = fig.add_subplot(gs[0, 1])
        self.render_ward_burden(ax_burden, mdro_cases, mdro_key, max_data_date)
        return fig, {"heatmap": ax_heat, "ward_burden": ax_burden}

    def render_risk_dashboard(self, mdro_key, time_series, indicators):
        fig = plt.figure(figsize=(16, 10), dpi=100)
        fig.patch.set_facecolor(self.config.BG_PRIMARY)
        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1, 1],
                               hspace=0.50, wspace=0.28,
                               left=0.09, right=0.98, top=0.88, bottom=0.10)
        ax_risk = fig.add_subplot(gs[0, 0])
        self.render_outbreak_risk(ax_risk, indicators, mdro_key)
        ax_pressure = fig.add_subplot(gs[0, 1])
        self.render_colonization_pressure(ax_pressure, time_series, mdro_key)
        ax_features = fig.add_subplot(gs[1, 0])
        self.render_feature_importance_panel(ax_features, indicators, mdro_key)
        ax_expected = fig.add_subplot(gs[1, 1])
        self.render_expected_cases(ax_expected, indicators, mdro_key)
        return fig, {"outbreak_risk": ax_risk, "colonization_pressure": ax_pressure,
                     "feature_importance": ax_features, "expected_cases": ax_expected}

    def render_full_dashboard(self, mdro_key, dates, indicators,
                              mdro_cases=None, aggregation="daily", incomplete_period_info=None):
        axes_map: Dict[str, plt.Axes] = {}
        fig = plt.figure(figsize=(16, 12), dpi=100)
        fig.patch.set_facecolor(self.config.BG_PRIMARY)
        gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[2.2, 1],
                               hspace=0.46, wspace=0.28,
                               left=0.085, right=0.98, top=0.88, bottom=0.09)
        ax_main = fig.add_subplot(gs[0, :])
        self.render_stock_chart(ax_main, dates, indicators, mdro_key,
                                incomplete_period_info=incomplete_period_info,
                                aggregation=aggregation)
        axes_map["stock_chart"] = ax_main
        ax_heat = fig.add_subplot(gs[1, 0])
        if mdro_cases is not None and not mdro_cases.empty:
            self.render_ward_heatmap(ax_heat, mdro_cases, mdro_key, aggregation)
        else:
            self._style_ax(ax_heat, "Ward Heatmap (no data)")
        axes_map["heatmap"] = ax_heat
        ax_feat = fig.add_subplot(gs[1, 1])
        self.render_feature_importance_panel(ax_feat, indicators, mdro_key)
        axes_map["feature_importance"] = ax_feat
        return fig, axes_map

    def render_overview_dashboard(self, all_time_series, all_indicators, incomplete_period_info=None):
        ip_all = incomplete_period_info or {}
        n = len(MDRO_REGISTRY)
        fig, axes = plt.subplots(n, 1, figsize=(14, 2.5 * n), dpi=100,
                                 gridspec_kw={"hspace": 0.5})
        fig.patch.set_facecolor(self.config.BG_PRIMARY)
        if n == 1:
            axes = [axes]
        axes_map: Dict[str, plt.Axes] = {}
        for i, (mdro_key, defn) in enumerate(MDRO_REGISTRY.items()):
            ax = axes[i]
            axes_map[f"overview_{mdro_key}"] = ax
            ts = all_time_series.get(mdro_key)
            ind = all_indicators.get(mdro_key, {})
            ip = ip_all.get(mdro_key, {})
            if ts is None or ts.empty:
                self._style_ax(ax, f"{defn.display_name} — No Data")
                continue
            dates = ts["date"].values
            raw = ind.get("raw", ts["count"].values.astype(float))
            x = np.arange(len(raw))
            has_ip = ip.get("count") is not None
            if has_ip:
                ip_count = float(ip["count"])
                ext_x, ext_raw = np.append(x, len(x)), np.append(raw, ip_count)
            else:
                ext_x, ext_raw = x, raw
            ax.fill_between(ext_x, 0, ext_raw, color=defn.color, alpha=0.15, zorder=2)
            ax.plot(ext_x, ext_raw, color=defn.color, linewidth=1.2, alpha=0.8, zorder=3)
            if has_ip:
                ax.plot([x[-1], len(x)], [raw[-1], ip_count], color=defn.color,
                        linewidth=1.5, alpha=0.6, linestyle="--", zorder=4)
                ax.scatter([len(x)], [ip_count], color=defn.color, s=30, zorder=10,
                           edgecolors="white", linewidths=1)
            if ind.get("ema") is not None:
                ax.plot(x, ind["ema"], color="#38bdf8", linewidth=1, alpha=0.6, zorder=4)

            fc_start = len(ext_x)
            ml_fc, ee_fc = ind.get("ml_forecast"), ind.get("ee_forecast")
            bridge_val = ext_raw[-1] if len(ext_raw) > 0 else 0
            if ml_fc is not None and len(ml_fc) > 0:
                ml_x = np.arange(fc_start, fc_start + len(ml_fc))
                ax.plot([fc_start - 1, ml_x[0]], [bridge_val, ml_fc[0]],
                        color="#a78bfa", linewidth=1.5, alpha=0.7, linestyle="--", zorder=5)
                ax.plot(ml_x, ml_fc, color="#a78bfa", linewidth=1.5, alpha=0.7, linestyle="--", zorder=5)
            if ee_fc is not None and len(ee_fc) > 0:
                ee_x = np.arange(fc_start, fc_start + len(ee_fc))
                ax.plot([fc_start - 1, ee_x[0]], [bridge_val, ee_fc[0]],
                        color="#22d3ee", linewidth=2, alpha=0.7, linestyle="-", zorder=6)
                ax.plot(ee_x, ee_fc, color="#22d3ee", linewidth=2, alpha=0.9, linestyle="-", zorder=6)

            ax.set_ylim(bottom=0)
            tick_step = max(1, len(dates) // 8)
            positions = list(range(0, len(dates), tick_step))
            labels = []
            for p in positions:
                try:
                    labels.append(pd.Timestamp(dates[p]).strftime("%d/%m"))
                except Exception:
                    labels.append("")
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)

            total = int(np.sum(raw)) + (int(ip["count"]) if has_ip else 0)
            ax.text(0.99, 0.92, f"Total: {total}", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", color=self.config.TEXT_SECONDARY, ha="right", va="top",
                    bbox=dict(facecolor=self.config.BG_CARD, edgecolor=self.config.GRID_COLOR,
                              alpha=0.8, boxstyle="round,pad=0.3"))
            if ee_fc is not None or ml_fc is not None:
                ax.text(0.99, 0.40, "⚡ SOLVAR", transform=ax.transAxes, fontsize=8,
                        fontweight="bold", color="#a78bfa", ha="right", va="top",
                        bbox=dict(facecolor=self.config.BG_CARD, edgecolor="#a78bfa",
                                  alpha=0.8, boxstyle="round,pad=0.2"))
            ee_m = ind.get("ee_evaluation")
            if ee_m and ee_m.is_valid and ee_m.auroc_ee is not None:
                auc_c = (self.config.POSITIVE_COLOR if ee_m.auroc_ee >= 0.80
                         else "#f59e0b" if ee_m.auroc_ee >= 0.60 else self.config.NEGATIVE_COLOR)
                ax.text(0.99, 0.18, f"AUC:{ee_m.auroc_ee:.2f}", transform=ax.transAxes,
                        fontsize=7, fontweight="bold", color=auc_c, ha="right", va="top",
                        bbox=dict(facecolor=self.config.BG_CARD, edgecolor=auc_c,
                                  alpha=0.8, boxstyle="round,pad=0.15"))
            self._style_ax(ax, f"{defn.icon_char}  {defn.display_name}  —  {defn.full_name}")
        return fig, axes_map


# ---------------------------------------------------------------- UI widgets
class OrganismSidebarCard(ctk.CTkFrame):
    def __init__(self, parent, mdro_key, defn, command, **kwargs):
        super().__init__(parent, fg_color="#111a2c", corner_radius=12,
                         border_width=1, border_color="#243047", **kwargs)
        self.mdro_key, self.defn, self.command = mdro_key, defn, command
        self._selected = False
        self._sparkline_data = None
        self._count_text = "—"
        self._change_text = "Awaiting analysis"
        self._change_color = "#64748b"
        self._redraw_after_id = None
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, bg="#111a2c", highlightthickness=0,
                                bd=0, height=112, cursor="hand2")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Button-1>", self._on_click)
        self.bind("<Button-1>", self._on_click)

    def _on_click(self, event=None):
        if self.command:
            self.command(self.mdro_key)

    def _on_canvas_configure(self, event=None):
        if self._redraw_after_id:
            self.after_cancel(self._redraw_after_id)
        self._redraw_after_id = self.after(30, self._full_redraw)

    def set_selected(self, selected):
        self._selected = selected
        surface = "#152238" if selected else "#111a2c"
        self.configure(fg_color=surface,
                       border_color=self.defn.color if selected else "#243047",
                       border_width=1)
        self.canvas.configure(bg=surface)
        self._full_redraw()

    def update_stats(self, current, change, change_pct):
        self._count_text = str(current)
        if change > 0:
            arrow, self._change_color = "↑", "#fb7185"
        elif change < 0:
            arrow, self._change_color = "↓", "#34d399"
        else:
            arrow, self._change_color = "→", "#94a3b8"
        self._change_text = f"{arrow} {abs(change)} vs prior period"
        self._full_redraw()

    def update_sparkline(self, data):
        self._sparkline_data = data.copy() if data is not None else None
        self._full_redraw()

    def _full_redraw(self):
        self.canvas.delete("all")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w <= 1 or h <= 1:
            return
        if self._selected:
            self.canvas.create_rectangle(0, 14, 3, h - 14, fill=self.defn.color, outline="")
        self.canvas.create_oval(14, 16, 22, 24, fill=self.defn.color, outline="")
        self.canvas.create_text(30, 12, text=self.defn.display_name, anchor="nw",
                                fill="#f1f5f9", font=("Segoe UI", 12, "bold"))
        self.canvas.create_text(w - 14, 10, text=self._count_text, anchor="ne",
                                fill="#f1f5f9", font=("Segoe UI", 22, "bold"))
        self.canvas.create_text(w - 14, 39, text="CURRENT PERIOD", anchor="ne",
                                fill="#64748b", font=("Segoe UI", 7, "bold"))
        data = self._sparkline_data
        if data is not None and len(data) >= 2:
            left, right, top, bottom = 14, w - 14, 56, h - 24
            plot_w, plot_h = max(right - left, 1), max(bottom - top, 1)
            min_val, max_val = float(np.min(data)), float(np.max(data))
            val_range = max(max_val - min_val, 1.0)
            step = plot_w / max(len(data) - 1, 1)
            coords = [(left + i * step,
                       bottom - ((float(data[i]) - min_val) / val_range) * plot_h)
                      for i in range(len(data))]
            line_pts = [v for point in coords for v in point]
            self.canvas.create_line(line_pts, fill=self.defn.color, width=2, smooth=True)
            lx, ly = coords[-1]
            self.canvas.create_oval(lx - 3, ly - 3, lx + 3, ly + 3,
                                    fill=self.defn.color, outline="#f1f5f9", width=1)
        self.canvas.create_text(14, h - 10, text=self._change_text, anchor="sw",
                                fill=self._change_color, font=("Segoe UI", 9))


class CollapsibleAlertsPanel(ctk.CTkFrame):
    def __init__(self, parent, title="ACTIVE ALERTS", **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        self.title = title
        self.is_expanded = False
        self.alert_count = 0
        self.alerts_data = []
        self.header_frame = ctk.CTkFrame(self, fg_color="#111a2c", corner_radius=12,
                                         border_width=1, border_color="#243047")
        self.header_frame.pack(fill="x")
        self.title_label = ctk.CTkLabel(self.header_frame, text=f"⌄  {title}",
                                        font=ctk.CTkFont(size=11, weight="bold"),
                                        text_color="#cbd5e1")
        self.title_label.pack(side="left", padx=14, pady=12)
        self.badge_canvas = tk.Canvas(self.header_frame, width=26, height=26,
                                      bg="#111a2c", highlightthickness=0)
        self.badge_canvas.pack(side="right", padx=12)
        for widget in (self.header_frame, self.title_label, self.badge_canvas):
            widget.bind("<Button-1>", self.toggle)
        self.content_frame = ctk.CTkScrollableFrame(self, fg_color="transparent", height=0)

    def toggle(self, event=None):
        if self.is_expanded:
            self.content_frame.pack_forget()
            self.title_label.configure(text=f"⌄  {self.title}")
            self.header_frame.configure(fg_color="#111a2c", border_color="#243047")
        else:
            self.content_frame.pack(fill="x", expand=True, pady=(6, 0))
            self.content_frame.configure(height=210)
            self.title_label.configure(text=f"⌃  {self.title}")
            self.header_frame.configure(fg_color="#152238", border_color="#334155")
        self.is_expanded = not self.is_expanded

    def _draw_badge(self, color="#fb7185"):
        self.badge_canvas.delete("all")
        if self.alert_count > 0:
            self.badge_canvas.create_oval(3, 3, 23, 23, fill=color, outline="")
            txt = str(self.alert_count) if self.alert_count < 99 else "99+"
            self.badge_canvas.create_text(13, 13, text=txt, fill="#07111f",
                                          font=("Segoe UI", 9, "bold"))

    def flash(self, times=8):
        if self.alert_count == 0:
            return
        state = {"i": 0}

        def _step():
            if not self.winfo_exists():
                return
            self._draw_badge("#fbbf24" if state["i"] % 2 else "#fb7185")
            state["i"] += 1
            if state["i"] < times:
                self.after(250, _step)
        _step()

    def update_alerts(self, alerts):
        self.alerts_data = alerts
        self.alert_count = len(alerts)
        self._draw_badge()
        for widget in self.content_frame.winfo_children():
            widget.destroy()
        if not alerts:
            ctk.CTkLabel(self.content_frame, text="No active alerts",
                         text_color="#64748b", font=ctk.CTkFont(size=11)).pack(pady=12)
            return
        sev_colors = {"critical": "#fb7185", "high": "#fbbf24",
                      "medium": "#60a5fa", "info": "#94a3b8"}
        for alert in alerts:
            color = sev_colors.get(alert.severity, "#94a3b8")
            card = ctk.CTkFrame(self.content_frame, fg_color="#0c1220", corner_radius=10,
                                border_width=1, border_color="#243047")
            card.pack(fill="x", padx=2, pady=4)
            ctk.CTkLabel(card, text=alert.severity.upper(), text_color=color,
                         font=ctk.CTkFont(size=8, weight="bold"),
                         anchor="w").pack(fill="x", padx=12, pady=(10, 0))
            ctk.CTkLabel(card, text=alert.title, font=ctk.CTkFont(size=11, weight="bold"),
                         text_color="#e2e8f0", wraplength=225, justify="left",
                         anchor="w").pack(fill="x", padx=12, pady=(2, 0))
            ctk.CTkLabel(card, text=alert.message, font=ctk.CTkFont(size=10),
                         text_color="#94a3b8", wraplength=225, justify="left",
                         anchor="w").pack(fill="x", padx=12, pady=(4, 10))
            if alert.shap_explanation:
                ctk.CTkLabel(card, text=alert.shap_explanation,
                             font=ctk.CTkFont(size=9), text_color="#a78bfa",
                             wraplength=225, justify="left",
                             anchor="w").pack(fill="x", padx=12, pady=(0, 10))


class CollapsiblePerformancePanel(ctk.CTkFrame):
    def __init__(self, parent, title="MODEL PERFORMANCE", **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        self.title = title
        self.is_expanded = False
        self.header_frame = ctk.CTkFrame(self, fg_color="#111a2c", corner_radius=12,
                                         border_width=1, border_color="#243047")
        self.header_frame.pack(fill="x")
        self.title_label = ctk.CTkLabel(self.header_frame, text=f"⌄  {title}",
                                        font=ctk.CTkFont(size=11, weight="bold"),
                                        text_color="#cbd5e1")
        self.title_label.pack(side="left", padx=14, pady=12)
        self.status_badge = ctk.CTkLabel(self.header_frame, text="",
                                         font=ctk.CTkFont(size=9, weight="bold"),
                                         text_color="#64748b")
        self.status_badge.pack(side="right", padx=12)
        for widget in (self.header_frame, self.title_label, self.status_badge):
            widget.bind("<Button-1>", self.toggle)
        self.content_frame = ctk.CTkScrollableFrame(self, fg_color="transparent", height=0)
        self._metrics_label = ctk.CTkLabel(
            self.content_frame, text="Run analysis to view validation metrics",
            font=ctk.CTkFont(size=10), text_color="#64748b", justify="left", anchor="w")
        self._metrics_label.pack(padx=10, pady=(4, 8), fill="x")

    def toggle(self, event=None):
        if self.is_expanded:
            self.content_frame.pack_forget()
            self.title_label.configure(text=f"⌄  {self.title}")
            self.header_frame.configure(fg_color="#111a2c", border_color="#243047")
        else:
            self.content_frame.pack(fill="x", expand=True, pady=(6, 0))
            self.content_frame.configure(height=230)
            self.title_label.configure(text=f"⌃  {self.title}")
            self.header_frame.configure(fg_color="#152238", border_color="#334155")
        self.is_expanded = not self.is_expanded

    def update_metrics(self, text, text_color="#94a3b8", badge_text="", badge_color="#64748b"):
        self._metrics_label.configure(text=text, text_color=text_color)
        self.status_badge.configure(text=badge_text, text_color=badge_color)


# ---------------------------------------------------------------- developer console
class DeveloperConsole(ctk.CTkToplevel):
    """Presentation controls for demo scenarios, test alerts, and simulation time."""

    def __init__(self, panel: "MDRODashboardPanel"):
        super().__init__(panel)
        self.panel = panel
        self.title("SOLVAR — Developer Console")
        self.geometry("840x780")
        self.minsize(760, 700)
        self.configure(fg_color="#070b14")
        try:
            self.attributes("-topmost", True)
        except Exception:
            pass
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self._log_handler: Optional[logging.Handler] = None
        self._build_ui()
        self._attach_log_handler()
        self.log("Developer console ready. Shortcut: Ctrl+Shift+D")
        if self.panel._baseline_df is not None:
            self.log(f"Baseline dataset: {len(self.panel._baseline_df):,} lab records.")
        else:
            self.log("No dataset loaded — generate a fresh demo dataset.", "WARN")

    # ---------------- UI ----------------
    def _build_ui(self):
        header = ctk.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=24, pady=(22, 16))
        ctk.CTkLabel(header, text="PRESENTATION CONTROLS", text_color="#2dd4bf",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(header, text="Developer Console", text_color="#f1f5f9",
                     font=ctk.CTkFont(size=24, weight="bold")).pack(anchor="w", pady=(2, 2))
        ctk.CTkLabel(header,
                     text="Control simulation time and run real pipeline scenarios with synthetic isolates.",
                     font=ctk.CTkFont(size=11), text_color="#64748b").pack(anchor="w")

        date_card = ctk.CTkFrame(self, fg_color="#111a2c", corner_radius=14,
                                 border_width=1, border_color="#243047")
        date_card.pack(fill="x", padx=24, pady=(0, 14))
        date_header = ctk.CTkFrame(date_card, fg_color="transparent")
        date_header.pack(fill="x", padx=16, pady=(14, 8))
        ctk.CTkLabel(date_header, text="SIMULATION DATE", text_color="#cbd5e1",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(side="left")
        ctk.CTkLabel(date_header, text="YYYY-MM-DD", text_color="#64748b",
                     font=ctk.CTkFont(size=9)).pack(side="right")
        active_date = self.panel._current_date_override or pd.Timestamp.now().normalize()
        self._date_var = ctk.StringVar(value=active_date.strftime("%Y-%m-%d"))
        date_row = ctk.CTkFrame(date_card, fg_color="transparent")
        date_row.pack(fill="x", padx=16)
        self._date_entry = ctk.CTkEntry(
            date_row, textvariable=self._date_var, height=38, fg_color="#0c1220",
            border_color="#334155", text_color="#f1f5f9", font=ctk.CTkFont(size=12))
        self._date_entry.pack(side="left", fill="x", expand=True)
        self._date_entry.bind("<Return>", lambda event: self._apply_current_date())
        ctk.CTkButton(date_row, text="Apply Date", width=110, height=38,
                      fg_color="#2dd4bf", hover_color="#14b8a6", text_color="#07111f",
                      corner_radius=9, font=ctk.CTkFont(size=11, weight="bold"),
                      command=self._apply_current_date).pack(side="left", padx=(8, 0))
        ctk.CTkButton(date_row, text="Use System Date", width=125, height=38,
                      fg_color="#1e293b", hover_color="#334155", text_color="#cbd5e1",
                      corner_radius=9, font=ctk.CTkFont(size=11),
                      command=self._use_system_date).pack(side="left", padx=(8, 0))
        self._date_status = ctk.CTkLabel(
            date_card, text="Synthetic data is regenerated at this date; real datasets are never modified.",
            text_color="#64748b", font=ctk.CTkFont(size=9), justify="left")
        self._date_status.pack(fill="x", padx=16, pady=(8, 14))

        params = ctk.CTkFrame(self, fg_color="#111a2c", corner_radius=14,
                              border_width=1, border_color="#243047")
        params.pack(fill="x", padx=24, pady=(0, 12))
        ctk.CTkLabel(params, text="OUTBREAK SCENARIO", text_color="#cbd5e1",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w", padx=16, pady=(14, 8))
        row1 = ctk.CTkFrame(params, fg_color="transparent")
        row1.pack(fill="x", padx=16, pady=2)
        combo_style = dict(height=34, font=ctk.CTkFont(size=11), fg_color="#0c1220",
                           border_color="#334155", button_color="#334155")
        ctk.CTkLabel(row1, text="Organism", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").pack(side="left")
        self._mdro_var = ctk.StringVar(value="CRE")
        ctk.CTkComboBox(row1, variable=self._mdro_var, values=list(MDRO_REGISTRY.keys()),
                        width=100, **combo_style).pack(side="left", padx=(8, 24))
        ctk.CTkLabel(row1, text="Ward", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").pack(side="left")
        self._ward_var = ctk.StringVar(value="ICU")
        ctk.CTkComboBox(row1, variable=self._ward_var,
                        values=DemoDataGenerator.WARDS + ["Mixed"], width=130,
                        **combo_style).pack(side="left", padx=8)
        row2 = ctk.CTkFrame(params, fg_color="transparent")
        row2.pack(fill="x", padx=16, pady=(10, 2))
        self._cases_lbl = ctk.CTkLabel(row2, text="Cases / week   14", font=ctk.CTkFont(size=10),
                                       text_color="#94a3b8", width=125)
        self._cases_lbl.pack(side="left")
        self._cases_slider = ctk.CTkSlider(
            row2, from_=4, to=30, number_of_steps=26, progress_color="#2dd4bf",
            button_color="#2dd4bf", button_hover_color="#14b8a6",
            command=lambda v: self._cases_lbl.configure(text=f"Cases / week   {int(v)}"))
        self._cases_slider.set(14)
        self._cases_slider.pack(side="left", fill="x", expand=True, padx=8)
        row3 = ctk.CTkFrame(params, fg_color="transparent")
        row3.pack(fill="x", padx=16, pady=(2, 14))
        self._weeks_lbl = ctk.CTkLabel(row3, text="Duration   3 weeks", font=ctk.CTkFont(size=10),
                                       text_color="#94a3b8", width=125)
        self._weeks_lbl.pack(side="left")
        self._weeks_slider = ctk.CTkSlider(
            row3, from_=2, to=8, number_of_steps=6, progress_color="#2dd4bf",
            button_color="#2dd4bf", button_hover_color="#14b8a6",
            command=lambda v: self._weeks_lbl.configure(text=f"Duration   {int(v)} weeks"))
        self._weeks_slider.set(3)
        self._weeks_slider.pack(side="left", fill="x", expand=True, padx=8)

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=24, pady=(0, 10))
        btn_cfg = dict(height=38, corner_radius=10, font=ctk.CTkFont(size=11, weight="bold"))
        ctk.CTkButton(btns, text="Inject Acute Outbreak", fg_color="#9f1239",
                      hover_color="#be123c", command=self._inject_outbreak,
                      **btn_cfg).grid(row=0, column=0, padx=(0, 5), pady=4, sticky="ew")
        ctk.CTkButton(btns, text="Inject Slow Surge", fg_color="#92400e",
                      hover_color="#b45309", command=self._inject_surge,
                      **btn_cfg).grid(row=0, column=1, padx=(5, 0), pady=4, sticky="ew")
        ctk.CTkButton(btns, text="Multi-MDRO Spike", fg_color="#5b21b6",
                      hover_color="#6d28d9", command=self._inject_multi,
                      **btn_cfg).grid(row=1, column=0, padx=(0, 5), pady=4, sticky="ew")
        ctk.CTkButton(btns, text="Fire Visual Test Alerts", fg_color="#1d4ed8",
                      hover_color="#2563eb", command=self._fire_test_alerts,
                      **btn_cfg).grid(row=1, column=1, padx=(5, 0), pady=4, sticky="ew")
        ctk.CTkButton(btns, text="Reset to Baseline", fg_color="#1e293b",
                      hover_color="#334155", command=self._reset_data,
                      **btn_cfg).grid(row=2, column=0, padx=(0, 5), pady=4, sticky="ew")
        ctk.CTkButton(btns, text="Generate Fresh Demo Data", fg_color="#0f766e",
                      hover_color="#0d9488", command=self._generate_demo_data,
                      **btn_cfg).grid(row=2, column=1, padx=(5, 0), pady=4, sticky="ew")
        btns.grid_columnconfigure((0, 1), weight=1)

        self._scenario_status = ctk.CTkLabel(self, text="BASELINE  ·  No scenario active",
                                             font=ctk.CTkFont(size=10, weight="bold"),
                                             text_color="#64748b")
        self._scenario_status.pack(padx=26, anchor="w", pady=(0, 8))
        ctk.CTkLabel(self, text="ACTIVITY LOG", font=ctk.CTkFont(size=9, weight="bold"),
                     text_color="#64748b").pack(padx=26, anchor="w")
        self._log_box = ctk.CTkTextbox(self, fg_color="#0c1220", text_color="#a7f3d0",
                                       border_width=1, border_color="#243047", corner_radius=12,
                                       font=ctk.CTkFont(family="Menlo", size=10),
                                       state="disabled", wrap="word")
        self._log_box.pack(fill="both", expand=True, padx=24, pady=(6, 20))

    # ---------------- simulation date ----------------
    def _apply_current_date(self):
        try:
            parsed = pd.Timestamp(datetime.strptime(self._date_var.get().strip(), "%Y-%m-%d"))
        except ValueError:
            self._date_status.configure(text="Enter a valid date in YYYY-MM-DD format.",
                                        text_color="#fb7185")
            self.log("Invalid simulation date. Expected YYYY-MM-DD.", "ERROR")
            return
        self._set_simulation_date(parsed.normalize())

    def _use_system_date(self):
        system_date = pd.Timestamp.now().normalize()
        self._date_var.set(system_date.strftime("%Y-%m-%d"))
        self._set_simulation_date(None)

    def _set_simulation_date(self, current_date):
        if self.panel._is_loading:
            self._date_status.configure(text="Wait for the current analysis to finish.",
                                        text_color="#fbbf24")
            return
        self.panel._current_date_override = current_date
        active_date = current_date or pd.Timestamp.now().normalize()
        self._date_var.set(active_date.strftime("%Y-%m-%d"))
        self._date_status.configure(
            text=f"Active date: {active_date.strftime('%d %B %Y')}  ·  Real datasets remain unchanged.",
            text_color="#34d399")
        self.log(f"Simulation date set to {active_date.strftime('%Y-%m-%d')}.")
        if self.panel._data_is_synthetic:
            self.log("Regenerating the synthetic baseline at the selected date…")
            df = DemoDataGenerator.generate(days=1095, current_date=active_date)
            self.panel._baseline_df = df
            self.panel._last_df = df
            self.panel._scenario_active = None
            self._scenario_status.configure(text="BASELINE  ·  No scenario active",
                                            text_color="#64748b")
            self.panel.refresh_dashboard()
        else:
            self.panel._ml_status_label.configure(
                text=f"● Simulation date {active_date.strftime('%d %b %Y')}  |  Real dataset unchanged",
                text_color="#2dd4bf")

    # ---------------- logging ----------------
    def log(self, msg: str, level: str = "INFO"):
        try:
            ts = datetime.now().strftime("%H:%M:%S")
            self._log_box.configure(state="normal")
            self._log_box.insert("end", f"[{ts}] [{level:<5s}] {msg}\n")
            self._log_box.see("end")
            self._log_box.configure(state="disabled")
        except Exception:
            pass

    def _attach_log_handler(self):
        console = self

        class _H(logging.Handler):
            def emit(self, record):
                try:
                    msg = record.getMessage()
                    lvl = record.levelname
                    console.after(0, lambda m=msg, l=lvl: console.log(m, l))
                except Exception:
                    pass

        h = _H(level=logging.INFO)
        logging.getLogger().addHandler(h)
        self._log_handler = h

    def _on_close(self):
        if self._log_handler is not None:
            try:
                logging.getLogger().removeHandler(self._log_handler)
            except Exception:
                pass
        self.panel._dev_console = None
        self.destroy()

    # ---------------- scenario plumbing ----------------
    def _require_baseline(self) -> bool:
        if self.panel._baseline_df is None:
            self.log("No baseline dataset — generate one first.", "WARN")
            return False
        return True

    def _apply_scenario(self, new_df: pd.DataFrame, desc: str):
        self.panel._last_df = new_df
        self.panel._scenario_active = desc
        self._scenario_status.configure(text=f"ACTIVE  ·  {desc}", text_color="#fbbf24")
        self.log(f"Scenario active → {desc}")
        self.log(f"Working dataset: {len(new_df):,} rows. Running pipeline…")
        self.panel.refresh_dashboard()

    def _inject_outbreak(self):
        if not self._require_baseline():
            return
        mk = self._mdro_var.get()
        cpw, wks, ward = int(self._cases_slider.get()), int(self._weeks_slider.get()), self._ward_var.get()
        self.log(f"Injecting acute {mk} outbreak: {cpw} cases/wk × {wks} wk @ {ward}…")
        df, desc = DemoDataGenerator.inject_acute_outbreak(
            self.panel._baseline_df, mk, cpw, wks, ward,
            current_date=self.panel._current_date_override)
        self._apply_scenario(df, desc)

    def _inject_surge(self):
        if not self._require_baseline():
            return
        mk = self._mdro_var.get()
        cpw, wks, ward = int(self._cases_slider.get()), int(self._weeks_slider.get()), self._ward_var.get()
        self.log(f"Injecting slow {mk} surge ramping to {cpw}/wk over {wks} wk @ {ward}…")
        df, desc = DemoDataGenerator.inject_slow_surge(
            self.panel._baseline_df, mk, cpw, wks, ward,
            current_date=self.panel._current_date_override)
        self._apply_scenario(df, desc)

    def _inject_multi(self):
        if not self._require_baseline():
            return
        cpw, wks = int(self._cases_slider.get()), int(self._weeks_slider.get())
        self.log(f"Injecting multi-MDRO spike (CRE+MRSA+VRE) × {wks} wk…")
        df, desc = DemoDataGenerator.inject_multi_mdro_spike(
            self.panel._baseline_df, cpw, wks,
            current_date=self.panel._current_date_override)
        self._apply_scenario(df, desc)

    def _reset_data(self):
        if not self._require_baseline():
            return
        self.panel._last_df = self.panel._baseline_df
        self.panel._scenario_active = None
        self._scenario_status.configure(text="BASELINE  ·  No scenario active",
                                        text_color="#64748b")
        self.log("Baseline data restored. Running pipeline…")
        self.panel.refresh_dashboard()

    def _generate_demo_data(self):
        self.log("Generating synthetic demo dataset (~3 years of lab records)…")
        active_date = self.panel._current_date_override or pd.Timestamp.now().normalize()
        df = DemoDataGenerator.generate(days=1095, current_date=active_date)
        self.panel._baseline_df = df
        self.panel._last_df = df
        self.panel._data_is_synthetic = True
        self.panel._scenario_active = None
        self._scenario_status.configure(text="BASELINE  ·  No scenario active",
                                        text_color="#64748b")
        self.log(f"Generated {len(df):,} lab records. Running pipeline…")
        self.panel.refresh_dashboard()

    def _fire_test_alerts(self):
        self.log("Firing visual test alerts (critical / high / medium / info)…")
        test_alerts = [
            MDROAlert(severity="critical", mdro_type="CRE",
                      title="CRE — SOLVAR Outbreak Risk (Next Period)",
                      message=("Ensembled P(outbreak next period) = 0.87 vs calibrated decision "
                               "threshold 0.30 (outbreak definition ≈ 6 cases). "
                               "Expected cases ≈ 9.4."),
                      value=0.87, is_predictive=True,
                      shap_explanation="Driven by: lag_beta_1 ↑ (42%), roll_mean_beta_7 ↑ (31%), week_sin ↑ (9%)"),
            MDROAlert(severity="high", mdro_type="MRSA",
                      title="MRSA — SOLVAR Outbreak Risk (Next Period)",
                      message=("Ensembled P(outbreak next period) = 0.64 vs calibrated decision "
                               "threshold 0.32 (outbreak definition ≈ 7 cases). "
                               "Expected cases ≈ 6.1."),
                      value=0.64, is_predictive=True,
                      shap_explanation="Driven by: lag_count_1 ↑ (38%), roll_std_beta_7 ↑ (22%)"),
            MDROAlert(severity="medium", mdro_type="ALL",
                      title="Multivariate Anomaly — Watch",
                      message="Latest period flagged as unusual across organisms.",
                      value=1.0),
            MDROAlert(severity="info", mdro_type="VRE",
                      title="VRE — SOLVAR Early Warning (t+2/t+3)",
                      message=("Outbreak probability exceeds the calibrated threshold at an "
                               "extended horizon (t+2: P = 0.34; threshold 0.30). Supports "
                               "resource pre-planning without committing acute interventions."),
                      value=0.34, is_predictive=True),
        ]
        self.panel._update_alerts_panel(test_alerts)
        self.log("Test alerts pushed to the ALERTS panel (overwritten on next refresh).")


# ---------------------------------------------------------------- authentication
class SOLVARLogin(ctk.CTkFrame):
    DEMO_USERNAME = "guest"
    DEMO_PASSWORD = "1234"

    def __init__(self, parent, on_success, **kwargs):
        super().__init__(parent, fg_color="#070b14", **kwargs)
        self.on_success = on_success
        self._password_visible = False
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=2)
        self.grid_rowconfigure(0, weight=1)

        hero = ctk.CTkFrame(self, fg_color="#0c1220", corner_radius=0)
        hero.grid(row=0, column=0, sticky="nsew")
        brand = ctk.CTkFrame(hero, fg_color="transparent")
        brand.pack(anchor="nw", padx=64, pady=(52, 0))
        ctk.CTkLabel(brand, text="S", width=46, height=46, fg_color="#2dd4bf",
                     text_color="#07111f", corner_radius=14,
                     font=ctk.CTkFont(size=24, weight="bold")).pack(side="left")
        brand_text = ctk.CTkFrame(brand, fg_color="transparent")
        brand_text.pack(side="left", padx=14)
        ctk.CTkLabel(brand_text, text="SOLVAR", text_color="#f1f5f9",
                     font=ctk.CTkFont(size=23, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(brand_text, text="Build 1083", text_color="#64748b",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w")

        message = ctk.CTkFrame(hero, fg_color="transparent")
        message.pack(anchor="w", padx=64, pady=(110, 0))
        ctk.CTkLabel(message, text="FROM SIGNAL TO ACTION", text_color="#2dd4bf",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(message, text="See the signal.\nProtect the ward.", text_color="#f1f5f9",
                     font=ctk.CTkFont(size=42, weight="bold"), justify="left").pack(anchor="w", pady=(12, 16))
        ctk.CTkLabel(message,
                     text="Prospective surveillance for multidrug-resistant organisms,\n"
                          "built to help infection-control teams act earlier.",
                     text_color="#94a3b8", font=ctk.CTkFont(size=14),
                     justify="left").pack(anchor="w")
        features = ctk.CTkFrame(hero, fg_color="transparent")
        features.pack(anchor="w", padx=64, pady=(52, 0))
        for title, subtitle in [
            ("Prospective outbreak risk", "Calibrated signals across multiple forecast horizons"),
            ("Ward-level intelligence", "Locate burden and emerging transmission hotspots"),
            ("Transparent validation", "Walk-forward performance and explainable forecasts"),
        ]:
            row = ctk.CTkFrame(features, fg_color="transparent")
            row.pack(fill="x", pady=10)
            ctk.CTkLabel(row, text="✓", width=28, height=28, fg_color="#12313a",
                         text_color="#2dd4bf", corner_radius=9,
                         font=ctk.CTkFont(size=12, weight="bold")).pack(side="left")
            text = ctk.CTkFrame(row, fg_color="transparent")
            text.pack(side="left", padx=12)
            ctk.CTkLabel(text, text=title, text_color="#e2e8f0",
                         font=ctk.CTkFont(size=12, weight="bold")).pack(anchor="w")
            ctk.CTkLabel(text, text=subtitle, text_color="#64748b",
                         font=ctk.CTkFont(size=10)).pack(anchor="w")
        ctk.CTkLabel(hero, text="CLINICAL SURVEILLANCE  /  DECISION SUPPORT",
                     text_color="#475569", font=ctk.CTkFont(size=9, weight="bold")).pack(
            side="bottom", anchor="w", padx=64, pady=40)

        form_side = ctk.CTkFrame(self, fg_color="#070b14")
        form_side.grid(row=0, column=1, sticky="nsew")
        form = ctk.CTkFrame(form_side, fg_color="transparent", width=380)
        form.place(relx=0.5, rely=0.48, anchor="center")
        ctk.CTkLabel(form, text="WELCOME BACK", text_color="#2dd4bf",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(form, text="Sign in to SOLVAR", text_color="#f1f5f9",
                     font=ctk.CTkFont(size=28, weight="bold")).pack(anchor="w", pady=(5, 4))
        ctk.CTkLabel(form, text="Access your infection-control workspace.",
                     text_color="#64748b", font=ctk.CTkFont(size=12)).pack(anchor="w", pady=(0, 30))
        ctk.CTkLabel(form, text="Username", text_color="#cbd5e1",
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", pady=(0, 7))
        self._username_var = ctk.StringVar(value=self.DEMO_USERNAME)
        self.username_entry = ctk.CTkEntry(
            form, textvariable=self._username_var, height=46, fg_color="#111a2c",
            border_color="#243047", text_color="#f1f5f9", corner_radius=10,
            font=ctk.CTkFont(size=12))
        self.username_entry.pack(fill="x", pady=(0, 18))
        ctk.CTkLabel(form, text="Password", text_color="#cbd5e1",
                     font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", pady=(0, 7))
        password_row = ctk.CTkFrame(form, fg_color="transparent")
        password_row.pack(fill="x")
        self._password_var = ctk.StringVar(value=self.DEMO_PASSWORD)
        self.password_entry = ctk.CTkEntry(
            password_row, textvariable=self._password_var, show="•", height=46,
            fg_color="#111a2c", border_color="#243047", text_color="#f1f5f9",
            corner_radius=10, font=ctk.CTkFont(size=12))
        self.password_entry.pack(side="left", fill="x", expand=True)
        self._show_password_btn = ctk.CTkButton(
            password_row, text="Show", width=62, height=46, fg_color="#111a2c",
            hover_color="#1e293b", text_color="#94a3b8", border_width=1,
            border_color="#243047", corner_radius=10, command=self._toggle_password)
        self._show_password_btn.pack(side="left", padx=(8, 0))
        self._error_label = ctk.CTkLabel(form, text="", text_color="#fb7185",
                                         font=ctk.CTkFont(size=10))
        self._error_label.pack(anchor="w", pady=(8, 0))
        self._login_button = ctk.CTkButton(
            form, text="Sign In", height=46, fg_color="#2dd4bf", hover_color="#14b8a6",
            text_color="#07111f", corner_radius=10,
            font=ctk.CTkFont(size=12, weight="bold"), command=self._submit)
        self._login_button.pack(fill="x", pady=(8, 18))
        demo = ctk.CTkFrame(form, fg_color="#0c1220", corner_radius=10,
                            border_width=1, border_color="#243047")
        demo.pack(fill="x")
        ctk.CTkLabel(demo, text="DEMONSTRATION ACCESS", text_color="#64748b",
                     font=ctk.CTkFont(size=8, weight="bold")).pack(anchor="w", padx=14, pady=(12, 2))
        ctk.CTkLabel(demo, text="Username: guest   ·   Password: 1234",
                     text_color="#94a3b8", font=ctk.CTkFont(size=11)).pack(
            anchor="w", padx=14, pady=(0, 12))
        self.username_entry.bind("<Return>", lambda event: self._submit())
        self.password_entry.bind("<Return>", lambda event: self._submit())
        self.after(150, self.username_entry.focus_set)

    def _toggle_password(self):
        self._password_visible = not self._password_visible
        self.password_entry.configure(show="" if self._password_visible else "•")
        self._show_password_btn.configure(text="Hide" if self._password_visible else "Show")

    def _submit(self):
        if (self._username_var.get().strip() == self.DEMO_USERNAME
                and self._password_var.get() == self.DEMO_PASSWORD):
            self._error_label.configure(text="")
            self.on_success()
        else:
            self._error_label.configure(text="Incorrect username or password. Try the demo credentials.")


# ---------------------------------------------------------------- main panel
class MDRODashboardPanel(ctk.CTkFrame):
    def __init__(self, parent, data_manager=None, display_name="Guest",
                 on_logout=None, **kwargs):
        super().__init__(parent, fg_color="#070b14", **kwargs)
        self.data_manager = data_manager
        self.display_name = display_name
        self.on_logout = on_logout
        self.config = DashboardConfig()
        self.forecaster = MDROForecaster(self.config)
        self.renderer = MDROChartRenderer(self.config)

        self._selected_mdro = "CRE"
        self._selected_aggregation = "weekly"
        self._selected_lookback = 3650
        self._selected_ward = "All"
        self._pipeline_results: Optional[Dict] = None
        self._figures: List[plt.Figure] = []
        self._organism_cards: Dict[str, OrganismSidebarCard] = {}
        self._last_df: Optional[pd.DataFrame] = None
        self._baseline_df: Optional[pd.DataFrame] = None
        self._scenario_active: Optional[str] = None
        self._current_date_override: Optional[pd.Timestamp] = None
        self._data_is_synthetic = False
        self._chart_tooltip: Optional[ChartInfoTooltip] = None
        self._chart_tooltips: List[ChartInfoTooltip] = []
        self._chart_tabs = None
        self._pipeline_lock = threading.Lock()
        self._is_loading: bool = False
        self._dev_console: Optional[DeveloperConsole] = None

        self._setup_ui()
        self.after(200, self._bind_shortcuts)

    # ---------------- UI ----------------
    def _setup_ui(self):
        sidebar = ctk.CTkFrame(self, fg_color="#0c1220", width=280, corner_radius=0)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        content_area = ctk.CTkFrame(self, fg_color="#070b14")
        content_area.pack(side="right", fill="both", expand=True)

        brand = ctk.CTkFrame(sidebar, fg_color="transparent", height=78)
        brand.pack(fill="x", padx=20, pady=(20, 10))
        brand.pack_propagate(False)
        mark = ctk.CTkLabel(brand, text="S", width=40, height=40,
                            fg_color="#2dd4bf", text_color="#07111f",
                            corner_radius=12, font=ctk.CTkFont(size=22, weight="bold"))
        mark.pack(side="left")
        brand_text = ctk.CTkFrame(brand, fg_color="transparent")
        brand_text.pack(side="left", padx=12)
        ctk.CTkLabel(brand_text, text="SOLVAR", text_color="#f1f5f9",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(brand_text, text="Build 1083", text_color="#64748b",
                     font=ctk.CTkFont(size=8, weight="bold")).pack(anchor="w")

        controls = ctk.CTkFrame(sidebar, fg_color="#111a2c", corner_radius=14,
                                border_width=1, border_color="#243047")
        controls.pack(fill="x", padx=16, pady=(4, 14))
        ctk.CTkLabel(controls, text="ANALYSIS SCOPE", text_color="#64748b",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=14, pady=(14, 10))
        filter_grid = ctk.CTkFrame(controls, fg_color="transparent")
        filter_grid.pack(fill="x", padx=12)
        filter_grid.grid_columnconfigure((0, 1), weight=1)
        combo_style = dict(height=34, font=ctk.CTkFont(size=11), fg_color="#0c1220",
                           border_color="#243047", button_color="#334155",
                           button_hover_color="#475569", text_color="#e2e8f0")
        ctk.CTkLabel(filter_grid, text="Ward", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").grid(row=0, column=0, sticky="w", padx=2)
        ctk.CTkLabel(filter_grid, text="Lookback", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").grid(row=0, column=1, sticky="w", padx=2)
        self._ward_var = ctk.StringVar(value="All")
        self._ward_combo = ctk.CTkComboBox(
            filter_grid, variable=self._ward_var, values=["All"], width=122, **combo_style)
        self._ward_combo.grid(row=1, column=0, padx=(0, 4), pady=(4, 12), sticky="ew")
        ToolTip(self._ward_combo, "Filter to a specific hospital ward.\n'All' = facility-wide.")
        self._lookback_var = ctk.StringVar(value="All")
        self._lookback_combo = ctk.CTkComboBox(
            filter_grid, variable=self._lookback_var,
            values=["7 Days", "30 Days", "60 Days", "90 Days",
                    "6 Months", "1 Year", "2 Years", "All"], width=122, **combo_style)
        self._lookback_combo.grid(row=1, column=1, padx=(4, 0), pady=(4, 12), sticky="ew")
        ToolTip(self._lookback_combo, "Historical window used by the analysis.")
        ctk.CTkLabel(filter_grid, text="Aggregation", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").grid(row=2, column=0, sticky="w", padx=2)
        self._agg_var = ctk.StringVar(value="weekly")
        self._agg_combo = ctk.CTkSegmentedButton(
            filter_grid, variable=self._agg_var, values=["daily", "weekly", "monthly"],
            height=34, font=ctk.CTkFont(size=10), fg_color="#0c1220",
            selected_color="#2dd4bf", selected_hover_color="#14b8a6",
            unselected_color="#0c1220", unselected_hover_color="#1e293b",
            text_color="#cbd5e1", corner_radius=8)
        self._agg_combo.grid(row=3, column=0, columnspan=2, pady=(4, 10), sticky="ew")
        self._multihorizon_var = ctk.BooleanVar(value=self.config.INCLUDE_MULTIHORIZON)
        self._multihorizon_check = ctk.CTkCheckBox(
            filter_grid, text="Multi-horizon early warning", variable=self._multihorizon_var,
            font=ctk.CTkFont(size=10), text_color="#94a3b8", fg_color="#2dd4bf",
            hover_color="#14b8a6", border_color="#475569", checkmark_color="#07111f")
        self._multihorizon_check.grid(row=4, column=0, columnspan=2, pady=(0, 14), sticky="w")
        ToolTip(self._multihorizon_check, "Compute outbreak probabilities for t+1, t+2, and t+3.")

        nav_header = ctk.CTkFrame(sidebar, fg_color="transparent")
        nav_header.pack(fill="x", padx=20, pady=(0, 8))
        ctk.CTkLabel(nav_header, text="ORGANISM WORKSPACES", text_color="#64748b",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(side="left")
        self._organism_list_frame = ctk.CTkScrollableFrame(
            sidebar, fg_color="transparent", scrollbar_button_color="#243047",
            scrollbar_button_hover_color="#334155")
        self._organism_list_frame.pack(fill="both", expand=True, padx=12)
        self._btn_overview = ctk.CTkButton(
            self._organism_list_frame, text="⌁   Facility overview", anchor="w", height=42,
            fg_color="#111a2c", hover_color="#152238", text_color="#cbd5e1",
            border_width=1, border_color="#243047", corner_radius=12,
            font=ctk.CTkFont(size=12, weight="bold"),
            command=lambda: self._select_organism("OVERVIEW"))
        self._btn_overview.pack(fill="x", pady=(0, 8))
        for mdro_key, defn in MDRO_REGISTRY.items():
            card = OrganismSidebarCard(self._organism_list_frame, mdro_key=mdro_key,
                                       defn=defn, command=self._select_organism)
            card.pack(fill="x", pady=4)
            self._organism_cards[mdro_key] = card
            ToolTip(card, f"{defn.full_name}\n\nOpen detailed surveillance workspace.")
        self._organism_cards["CRE"].set_selected(True)

        account = ctk.CTkFrame(sidebar, fg_color="#111a2c", corner_radius=12,
                               border_width=1, border_color="#243047")
        account.pack(side="bottom", fill="x", padx=16, pady=(8, 16))
        name_parts = self.display_name.replace("Dr.", "").strip().split()
        initials = "".join(part[0].upper() for part in name_parts[:2]) or "G"
        ctk.CTkLabel(account, text=initials, width=36, height=36, fg_color="#12313a",
                     text_color="#2dd4bf", corner_radius=10,
                     font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(12, 10), pady=12)
        account_text = ctk.CTkFrame(account, fg_color="transparent")
        account_text.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(account_text, text=self.display_name, text_color="#e2e8f0",
                     font=ctk.CTkFont(size=10, weight="bold")).pack(anchor="w")
        ctk.CTkLabel(account_text, text="Infection Control Team", text_color="#64748b",
                     font=ctk.CTkFont(size=8)).pack(anchor="w")
        self._logout_button = ctk.CTkButton(
            account, text="Sign out", width=58, height=26, fg_color="transparent",
            hover_color="#1e293b", text_color="#64748b", font=ctk.CTkFont(size=9),
            command=self._logout)
        self._logout_button.pack(side="right", padx=(0, 8))
        ToolTip(self._logout_button, "Sign out and return to the login screen.")

        self._perf_panel = CollapsiblePerformancePanel(sidebar)
        self._perf_panel.pack(fill="x", padx=16, pady=(12, 6))
        ToolTip(self._perf_panel.header_frame,
                "Walk-forward validation and prospective outbreak risk. Click to expand.")
        self._alerts_panel = CollapsibleAlertsPanel(sidebar)
        self._alerts_panel.pack(side="bottom", fill="x", padx=16, pady=(6, 16))

        topbar = ctk.CTkFrame(content_area, fg_color="transparent")
        topbar.pack(fill="x", padx=28, pady=(24, 18))
        heading = ctk.CTkFrame(topbar, fg_color="transparent")
        heading.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(heading, text="SURVEILLANCE WORKSPACE", text_color="#2dd4bf",
                     font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w")
        self._context_title = ctk.CTkLabel(
            heading, text="CRE surveillance", text_color="#f1f5f9",
            font=ctk.CTkFont(size=26, weight="bold"))
        self._context_title.pack(anchor="w", pady=(2, 0))
        self._context_subtitle = ctk.CTkLabel(
            heading, text="Facility-wide  •  Weekly incidence  •  All available history",
            text_color="#64748b", font=ctk.CTkFont(size=11))
        self._context_subtitle.pack(anchor="w", pady=(2, 0))
        actions = ctk.CTkFrame(topbar, fg_color="transparent")
        actions.pack(side="right", anchor="n", pady=10)
        self._btn_dev = ctk.CTkButton(
            actions, text="Developer Console", width=150, height=38,
            fg_color="#111a2c", hover_color="#1e293b", text_color="#cbd5e1",
            border_width=1, border_color="#334155", corner_radius=10,
            font=ctk.CTkFont(size=11, weight="bold"), command=self._toggle_dev_console)
        self._btn_dev.pack(side="left", padx=(0, 8))
        ToolTip(self._btn_dev, "Open demo scenarios and simulation-date controls (Ctrl+Shift+D).")
        self._btn_refresh = ctk.CTkButton(
            actions, text="Run Analysis", width=130, height=38,
            fg_color="#2dd4bf", hover_color="#14b8a6", text_color="#07111f",
            corner_radius=10, font=ctk.CTkFont(size=11, weight="bold"),
            command=self.refresh_dashboard)
        self._btn_refresh.pack(side="left")
        ToolTip(self._btn_refresh, "Re-run statistical indicators, models, validation, and forecasts.")

        status_row = ctk.CTkFrame(content_area, fg_color="transparent")
        status_row.pack(fill="x", padx=30, pady=(0, 14))
        self._ml_status_label = ctk.CTkLabel(
            status_row, text="●  SOLVAR engine ready" if HAS_SKLEARN else "●  ML engine unavailable",
            font=ctk.CTkFont(size=10), text_color="#34d399" if HAS_SKLEARN else "#fbbf24",
            fg_color="#111a2c", corner_radius=12, padx=12, pady=6,
            justify="left", anchor="w")
        self._ml_status_label.pack(side="left")
        shap_tag = " + SHAP" if HAS_SHAP else ""
        xgb_tag = " + XGBoost" if HAS_XGB else ""
        ToolTip(self._ml_status_label, f"SOLVAR Hybrid EE + GBM{xgb_tag}{shap_tag}")

        self._summary_strip = ctk.CTkFrame(content_area, fg_color="transparent")
        self._summary_strip.pack(fill="x", padx=28, pady=(0, 18))
        self._summary_strip.grid_columnconfigure((0, 1, 2, 3), weight=1, uniform="summary")
        self._kpi_values: Dict[str, ctk.CTkLabel] = {}
        self._kpi_subtitles: Dict[str, ctk.CTkLabel] = {}
        for col, (key, label, value, subtitle, color) in enumerate([
            ("cases", "TOTAL INCIDENT CASES", "—", "Across monitored organisms", "#f1f5f9"),
            ("alerts", "ACTIVE ALERTS", "—", "Current risk signals", "#fbbf24"),
            ("forecast", "NEXT-PERIOD FORECAST", "—", "SOLVAR expected cases", "#2dd4bf"),
            ("auroc", "VALIDATION AUROC", "—", "Walk-forward discrimination", "#a78bfa"),
        ]):
            card = ctk.CTkFrame(self._summary_strip, fg_color="#111a2c", corner_radius=14,
                                border_width=1, border_color="#243047")
            card.grid(row=0, column=col, padx=(0 if col == 0 else 5, 0 if col == 3 else 5), sticky="nsew")
            ctk.CTkLabel(card, text=label, text_color="#64748b",
                         font=ctk.CTkFont(size=9, weight="bold")).pack(anchor="w", padx=16, pady=(14, 2))
            value_label = ctk.CTkLabel(card, text=value, text_color=color,
                                       font=ctk.CTkFont(size=25, weight="bold"))
            value_label.pack(anchor="w", padx=16)
            subtitle_label = ctk.CTkLabel(card, text=subtitle, text_color="#64748b",
                                          font=ctk.CTkFont(size=9))
            subtitle_label.pack(anchor="w", padx=16, pady=(0, 14))
            self._kpi_values[key] = value_label
            self._kpi_subtitles[key] = subtitle_label

        self._chart_frame = ctk.CTkFrame(content_area, fg_color="#111a2c", corner_radius=16,
                                         border_width=1, border_color="#243047")
        self._chart_frame.pack(fill="both", expand=True, padx=28, pady=(0, 26))
        self._placeholder = ctk.CTkLabel(
            self._chart_frame, text="Run analysis to open the surveillance workspace",
            font=ctk.CTkFont(size=14), text_color="#64748b")
        self._placeholder.pack(expand=True)

    def _bind_shortcuts(self):
        try:
            top = self.winfo_toplevel()
            top.bind("<Control-Shift-KeyPress-D>", lambda e: self._toggle_dev_console())
            top.bind("<Control-Shift-KeyPress-d>", lambda e: self._toggle_dev_console())
        except Exception:
            pass

    def _logout(self):
        if self._is_loading:
            self._ml_status_label.configure(text="● Finish the current analysis before signing out",
                                            text_color="#fbbf24")
            return
        if self._dev_console is not None:
            self._dev_console._on_close()
        top = self.winfo_toplevel()
        top.unbind("<Control-Shift-KeyPress-D>")
        top.unbind("<Control-Shift-KeyPress-d>")
        if self.on_logout:
            self.on_logout()

    def _toggle_dev_console(self):
        if self._dev_console is not None:
            try:
                if self._dev_console.winfo_exists():
                    self._dev_console.focus()
                    return
            except Exception:
                pass
        self._dev_console = DeveloperConsole(self)

    # ---------------- loading / pipeline ----------------
    def _show_loading(self):
        self._is_loading = True
        for w in self._chart_frame.winfo_children():
            w.destroy()
        loading = ctk.CTkFrame(self._chart_frame, fg_color="transparent")
        loading.pack(expand=True)
        ctk.CTkLabel(loading, text="ANALYSIS IN PROGRESS", text_color="#2dd4bf",
                     font=ctk.CTkFont(size=10, weight="bold")).pack()
        ctk.CTkLabel(loading, text="Building your surveillance view", text_color="#f1f5f9",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(pady=(8, 4))
        ctk.CTkLabel(loading,
                     text="Statistical indicators  •  ML training  •  Walk-forward validation",
                     font=ctk.CTkFont(size=11), text_color="#64748b").pack()
        self._btn_refresh.configure(state="disabled", text="Analyzing…")

    def _hide_loading(self):
        self._is_loading = False
        self._btn_refresh.configure(state="normal", text="Run Analysis")

    def _run_pipeline_in_thread(self, work_df):
        try:
            ward = self._selected_ward
            ward = ward if ward and ward != "All" else None
            with self._pipeline_lock:
                results = self.forecaster.run_pipeline(
                    df=work_df, aggregation=self._selected_aggregation,
                    lookback_days=self._selected_lookback, ward_filter=ward)
            self.after(0, lambda r=results: self._on_pipeline_complete(r))
        except Exception as e:
            logger.error(f"Pipeline thread error: {e}", exc_info=True)
            self.after(0, lambda err=str(e): self._on_pipeline_error(err))

    def _on_pipeline_complete(self, results):
        self._hide_loading()
        self._pipeline_results = results

        status_lines, status_color = [], "#34d399"
        if HAS_SKLEARN and self.config.ML_ENABLED:
            ml_res = results.get("ml_results")
            if ml_res and ml_res.get("ml_forecasts"):
                n = len(ml_res["ml_forecasts"])
                n_eval = sum(1 for m in ml_res.get("ee_evaluation", {}).values()
                             if m and m.is_valid)
                status_lines.append(f"● {n} models trained  ·  {n_eval} validated")
            else:
                status_lines.append("● Insufficient data for ML — increase lookback")
                status_color = "#fbbf24"
        else:
            status_lines.append("● Statistical analysis complete")
        max_date = results.get("max_data_date")
        if max_date is not None:
            current_date = self._current_date_override or pd.Timestamp.now().normalize()
            days_old = (current_date - max_date).days
            date_text = f"Data through {max_date.strftime('%d %b %Y')}"
            status_lines.append(f"{date_text} ({days_old}d ago)" if days_old > 0 else date_text)
        if self._current_date_override is not None:
            status_lines.append(f"Simulation date {self._current_date_override.strftime('%d %b %Y')}")
        if self._scenario_active:
            status_lines.append("Demo scenario active")
            status_color = "#fbbf24"
        self._ml_status_label.configure(text="   |   ".join(status_lines), text_color=status_color)

        self._update_sidebar_cards(results.get("summary", {}))
        self._update_alerts_panel(results.get("alerts", []))
        self._update_context()
        self._update_summary_strip()
        self._update_perf_display()
        self._render_charts()

    def _on_pipeline_error(self, error_msg):
        self._hide_loading()
        for w in self._chart_frame.winfo_children():
            w.destroy()
        ctk.CTkLabel(self._chart_frame, text=f"Pipeline error:\n{error_msg[:200]}",
                     text_color="#ef4444", font=ctk.CTkFont(size=13),
                     justify="center").pack(expand=True)

    def refresh_dashboard(self, df=None):
        if self._is_loading:
            return
        if df is not None:
            self._last_df = df.copy()
            self._data_is_synthetic = False
            if self._baseline_df is None:
                self._baseline_df = df.copy()
        if self._last_df is None and self.data_manager is not None:
            try:
                loaded = self.data_manager.get_all_data()
                if loaded is not None and not loaded.empty:
                    self._last_df = loaded
                    if self._baseline_df is None:
                        self._baseline_df = loaded.copy()
                    logger.info(f"Loaded {len(loaded)} records from data_manager")
            except Exception as e:
                logger.error(f"data_manager load failed: {e}")

        work_df = df if df is not None else self._last_df
        if work_df is None or work_df.empty:
            for w in self._chart_frame.winfo_children():
                w.destroy()
            ctk.CTkLabel(self._chart_frame,
                         text="No data available.\nOpen the dev console (Ctrl+Shift+D) to\n"
                              "generate a synthetic demo dataset.",
                         text_color="#f59e0b", font=ctk.CTkFont(size=14),
                         justify="center").pack(expand=True)
            return

        if "Ward" in work_df.columns:
            wards = sorted(work_df["Ward"].dropna().unique().tolist())
            self._ward_combo.configure(values=["All"] + wards)

        self._selected_aggregation = self._agg_combo.get()
        self._selected_ward = self._ward_combo.get()
        self.config.INCLUDE_MULTIHORIZON = bool(self._multihorizon_var.get())
        lookback_map = {"7 Days": 7, "30 Days": 30, "60 Days": 60, "90 Days": 90,
                        "6 Months": 180, "1 Year": 365, "2 Years": 730, "All": 3650}
        self._selected_lookback = lookback_map.get(self._lookback_combo.get(), 3650)
        self._update_context()

        self._show_loading()
        threading.Thread(target=self._run_pipeline_in_thread,
                         args=(work_df.copy(),), daemon=True).start()

    # ---------------- sidebar updates ----------------
    def _update_context(self):
        if self._selected_mdro == "OVERVIEW":
            title = "Facility overview"
        else:
            defn = MDRO_REGISTRY[self._selected_mdro]
            title = f"{defn.display_name} surveillance"
        ward = self._selected_ward or "All"
        ward_text = "Facility-wide" if ward == "All" else ward
        lookback = self._lookback_combo.get()
        history_text = "All available history" if lookback == "All" else f"{lookback} lookback"
        self._context_title.configure(text=title)
        self._context_subtitle.configure(
            text=f"{ward_text}  •  {self._selected_aggregation.title()} incidence  •  {history_text}")

    def _update_summary_strip(self):
        if not self._pipeline_results:
            return
        summary = self._pipeline_results.get("summary", {})
        indicators = self._pipeline_results.get("indicators", {})
        total_cases = sum(int(info.get("total_cases", 0)) for info in summary.values())
        self._kpi_values["cases"].configure(text=f"{total_cases:,}")
        alert_count = len(self._pipeline_results.get("alerts", []))
        self._kpi_values["alerts"].configure(
            text=str(alert_count), text_color="#fb7185" if alert_count else "#34d399")
        self._kpi_subtitles["alerts"].configure(
            text="Requires review" if alert_count else "No active risk signals")

        selected_keys = list(MDRO_REGISTRY) if self._selected_mdro == "OVERVIEW" else [self._selected_mdro]
        forecasts, aurocs = [], []
        for key in selected_keys:
            info = summary.get(key, {})
            forecast = info.get("forecast_ee")
            if forecast is None:
                forecast = info.get("forecast_ml")
            if forecast is not None:
                forecasts.append(float(forecast))
            evaluation = indicators.get(key, {}).get("ee_evaluation")
            if evaluation and evaluation.is_valid and evaluation.auroc_ee is not None:
                aurocs.append(float(evaluation.auroc_ee))
        self._kpi_values["forecast"].configure(
            text=f"{sum(forecasts):.1f}" if forecasts else "—")
        self._kpi_subtitles["forecast"].configure(
            text="Combined expected cases" if self._selected_mdro == "OVERVIEW"
            else f"{MDRO_REGISTRY[self._selected_mdro].display_name} expected cases")
        self._kpi_values["auroc"].configure(text=f"{np.mean(aurocs):.2f}" if aurocs else "—")
        self._kpi_subtitles["auroc"].configure(
            text=f"Mean across {len(aurocs)} validated models" if self._selected_mdro == "OVERVIEW"
            else "Walk-forward discrimination")

    def _build_sparkline_data(self, mdro_key):
        if not self._pipeline_results:
            return None
        ts = self._pipeline_results.get("time_series", {}).get(mdro_key)
        if ts is None or ts.empty:
            return None
        data = ts["count"].values.astype(float)
        if len(data) == 0:
            return None
        mx = self.config.SPARKLINE_MAX_POINTS
        return data[-mx:] if len(data) > mx else data

    def _update_sidebar_cards(self, summary):
        for mdro_key, card in self._organism_cards.items():
            info = summary.get(mdro_key)
            if info:
                card.update_stats(info.get("current_period", 0),
                                  info.get("change", 0), info.get("change_pct", 0))
            data = self._build_sparkline_data(mdro_key)
            if data is not None:
                card.update_sparkline(data)

    def _update_alerts_panel(self, alerts):
        self._alerts_panel.update_alerts(alerts)
        if any(a.severity == "critical" for a in alerts):
            if not self._alerts_panel.is_expanded:
                self._alerts_panel.toggle()
            self._alerts_panel.flash()
            try:
                self.bell()
            except Exception:
                pass

    def _update_perf_display(self):
        if self._pipeline_results is None:
            self._perf_panel.update_metrics("Run analysis first", text_color="#475569")
            return
        mk = self._selected_mdro
        ind_dict = self._pipeline_results.get("indicators", {})

        if mk == "OVERVIEW":
            lines, valid = [], 0
            for k, defn in MDRO_REGISTRY.items():
                ee = ind_dict.get(k, {}).get("ee_evaluation")
                if ee and ee.is_valid:
                    parts = []
                    if ee.auroc_ee is not None:
                        parts.append(f"AUC={ee.auroc_ee:.2f}")
                    if ee.rmse is not None:
                        parts.append(f"RMSE={ee.rmse:.2f}")
                    if ee.f1_ee is not None:
                        parts.append(f"F1={ee.f1_ee:.2f}")
                    if parts:
                        lines.append(f"{defn.display_name}: " + "  ".join(parts))
                        valid += 1
            if lines:
                self._perf_panel.update_metrics("\n".join(lines), text_color="#94a3b8",
                                                badge_text=f"{valid}/{len(MDRO_REGISTRY)}",
                                                badge_color="#22c55e")
            else:
                self._perf_panel.update_metrics("No validation data", text_color="#475569")
            return

        ind = ind_dict.get(mk, {})
        ee = ind.get("ee_evaluation")
        spf = ind.get("solvar_prob_forecast")
        parts: List[str] = []

        parts.append("── SOLVAR Walk-Forward Validation ──")
        if ee is not None and ee.is_valid:
            for label, val in [("AUROC", ee.auroc_ee), ("AUPRC", ee.auprc_ee),
                               ("F1-Score", ee.f1_ee), ("Sensitivity", ee.sensitivity_ee),
                               ("Specificity", ee.specificity_ee), ("PPV", ee.ppv_ee),
                               ("NPV", ee.npv_ee), ("RMSE", ee.rmse), ("MAE", ee.mae)]:
                if val is not None:
                    parts.append(f"{label}: {val:.3f}")
            if ee.calibrated_threshold_ee is not None:
                parts.append(f"Decision P(outbreak): {ee.calibrated_threshold_ee:.3f}")
            parts.append(f"Outbreak def: ≥{ee.outbreak_threshold:.1f} cases")
            parts.append(f"λ (epidemic): {ee.lambda_used:.3f}   α (dispersion): {ee.alpha_used:.3f}")
            parts.append(f"({ee.n_validation} periods, {ee.n_outbreaks} outbreaks)")
        else:
            parts.append("Not available (insufficient/sparse data)")

        if spf:
            parts.append("")
            parts.append("── Prospective Outbreak Risk ──")
            for j, p in enumerate(spf.get("p_solvar", [])):
                thr = spf.get("decision_threshold", 0.5)
                flag = " 🚨" if p >= thr else ""
                parts.append(f"P(outbreak t+{j + 1}) = {p:.2f}{flag}")
            if spf.get("decision_threshold") is not None:
                parts.append(f"(alert threshold {spf['decision_threshold']:.2f})")

        primary = ee.auroc_ee if (ee and ee.is_valid and ee.auroc_ee is not None) else None
        if primary is None:
            tc, badge_t, badge_c = "#94a3b8", "", "#475569"
        elif primary >= 0.80:
            tc, badge_t, badge_c = "#22c55e", "GOOD", "#22c55e"
        elif primary >= 0.60:
            tc, badge_t, badge_c = "#f59e0b", "FAIR", "#f59e0b"
        else:
            tc, badge_t, badge_c = "#ef4444", "POOR", "#ef4444"
        self._perf_panel.update_metrics("\n".join(parts), text_color=tc,
                                        badge_text=badge_t, badge_color=badge_c)

    # ---------------- charts ----------------
    def _select_organism(self, mdro_key):
        self._selected_mdro = mdro_key
        for key, card in self._organism_cards.items():
            card.set_selected(key == mdro_key)
        if mdro_key == "OVERVIEW":
            self._btn_overview.configure(fg_color="#152238", text_color="#f1f5f9",
                                         border_color="#2dd4bf")
        else:
            self._btn_overview.configure(fg_color="#111a2c", text_color="#cbd5e1",
                                         border_color="#243047")
        self._update_context()
        self._update_summary_strip()
        self._update_perf_display()
        self._render_charts()

    def _close_old_figures(self):
        for fig in self._figures:
            plt.close(fig)
        self._figures.clear()

    def _attach_figure(self, fig, axes_map, parent):
        self._figures.append(fig)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas_widget = canvas.get_tk_widget()
        canvas_widget.pack(fill="both", expand=True)
        tooltip = ChartInfoTooltip(fig, canvas_widget)
        for key, ax in axes_map.items():
            info_key = "stock_chart" if key.startswith("overview_") else key
            if info_key in CHART_INFO_TEXTS:
                tooltip.register(ax, CHART_INFO_TEXTS[info_key])
        self._chart_tooltip = tooltip
        self._chart_tooltips.append(tooltip)

    def _render_charts(self):
        for w in self._chart_frame.winfo_children():
            w.destroy()
        self._close_old_figures()
        self._chart_tooltip = None
        self._chart_tooltips = []
        self._chart_tabs = None
        if self._pipeline_results is None:
            ctk.CTkLabel(self._chart_frame, text="No data loaded. Run analysis to begin.",
                         text_color="#64748b", font=ctk.CTkFont(size=14)).pack(expand=True)
            return
        ts_dict = self._pipeline_results.get("time_series", {})
        ind_dict = self._pipeline_results.get("indicators", {})
        ip_dict = self._pipeline_results.get("incomplete_period_info", {})
        cases = self.forecaster.mdro_cases
        if cases is not None and self._selected_ward not in ("", "All"):
            cases = cases[cases["ward"] == self._selected_ward]
        try:
            if self._selected_mdro == "OVERVIEW":
                fig, axes_map = self.renderer.render_overview_dashboard(
                    ts_dict, ind_dict, incomplete_period_info=ip_dict)
                self._attach_figure(fig, axes_map, self._chart_frame)
                return

            mdro_key = self._selected_mdro
            ts, indicators = ts_dict.get(mdro_key), ind_dict.get(mdro_key, {})
            if ts is None or ts.empty or not indicators:
                ctk.CTkLabel(self._chart_frame, text=f"No data available for {mdro_key}",
                             text_color="#64748b", font=ctk.CTkFont(size=14)).pack(expand=True)
                return
            tabs = ctk.CTkTabview(
                self._chart_frame, fg_color="#111a2c", corner_radius=12,
                segmented_button_fg_color="#0c1220", segmented_button_selected_color="#12313a",
                segmented_button_selected_hover_color="#16424b",
                segmented_button_unselected_color="#0c1220",
                segmented_button_unselected_hover_color="#1e293b",
                text_color="#cbd5e1")
            tabs.pack(fill="both", expand=True, padx=8, pady=8)
            clinical_tab = tabs.add("Clinical Overview")
            ward_tab = tabs.add("Ward Intelligence")
            risk_tab = tabs.add("Risk Modelling")
            self._chart_tabs = tabs

            fig, axes_map = self.renderer.render_full_dashboard(
                mdro_key=mdro_key, dates=ts["date"].values, indicators=indicators,
                mdro_cases=cases, aggregation=self._selected_aggregation,
                incomplete_period_info=ip_dict.get(mdro_key))
            self._attach_figure(fig, axes_map, clinical_tab)
            fig, axes_map = self.renderer.render_ward_intelligence(
                mdro_key=mdro_key, mdro_cases=cases,
                aggregation=self._selected_aggregation,
                max_data_date=self._pipeline_results.get("max_data_date"))
            self._attach_figure(fig, axes_map, ward_tab)
            fig, axes_map = self.renderer.render_risk_dashboard(mdro_key, ts, indicators)
            self._attach_figure(fig, axes_map, risk_tab)
            tabs.set("Clinical Overview")
        except Exception as e:
            logger.error(f"Dashboard render error: {e}", exc_info=True)
            ctk.CTkLabel(self._chart_frame, text=f"Render error: {str(e)[:100]}",
                         text_color="#fb7185", font=ctk.CTkFont(size=12)).pack(expand=True)

    def destroy(self):
        self._close_old_figures()
        plt.close("all")
        super().destroy()


# ---------------------------------------------------------------- launcher
def launch_standalone(db_path=None):
    from solvar_qt import launch_standalone as launch_qt
    launch_qt(db_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s — %(levelname)s — %(message)s")
    launch_standalone()