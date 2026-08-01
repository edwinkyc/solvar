import os
import re
import logging
import hashlib
import threading
import matplotlib.colors as mcolors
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

HAS_SKLEARN = False
try:
    from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
    from sklearn.model_selection import TimeSeriesSplit, cross_val_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        mean_absolute_error,
        mean_squared_error,
        roc_auc_score,
        average_precision_score,
        f1_score as sklearn_f1_score,
        confusion_matrix,
        roc_curve,
    )
    HAS_SKLEARN = True
    logger.info("scikit-learn loaded. ML features enabled.")
except ImportError:
    HAS_SKLEARN = False
    GradientBoostingRegressor = IsolationForest = None
    TimeSeriesSplit = cross_val_score = None
    LogisticRegression = None
    mean_absolute_error = mean_squared_error = roc_auc_score = None
    average_precision_score = sklearn_f1_score = confusion_matrix = roc_curve = None
    logger.warning("scikit-learn not available. ML features disabled.")

HAS_STATSMODELS = False
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.simplefilter('ignore', ConvergenceWarning)
    HAS_STATSMODELS = True
    logger.info("statsmodels loaded. ARIMA baseline enabled.")
except ImportError:
    HAS_STATSMODELS = False
    ARIMA = ConvergenceWarning = None
    logger.warning("statsmodels not available. ARIMA baseline disabled.")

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
        frame = tk.Frame(
            tw, bg="#1e293b", bd=1, relief="solid",
            highlightbackground="#475569", highlightthickness=1,
        )
        frame.pack()
        tk.Label(
            frame, text=self.text, justify="left",
            bg="#1e293b", fg="#e2e8f0", font=("Segoe UI", 9),
            padx=8, pady=6, wraplength=self.wraplength,
        ).pack()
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
        ax.text(
            0.985, 0.93, "ℹ", transform=ax.transAxes,
            fontsize=11, color="#64748b", alpha=0.5,
            ha="right", va="top", fontweight="bold",
            bbox=dict(
                facecolor="#111538", alpha=0.8,
                edgecolor="#334155", boxstyle="round,pad=0.15",
                linewidth=0.5,
            ),
            zorder=100,
        )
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
        frame = tk.Frame(
            tw, bg="#0f172a", bd=1, relief="solid",
            highlightbackground="#475569", highlightthickness=1,
        )
        frame.pack()
        tk.Label(
            frame, text=text, justify="left", bg="#0f172a",
            fg="#e2e8f0", font=("Segoe UI", 9), padx=10, pady=8,
            wraplength=380,
        ).pack()
        self._tip = tw

    def _dismiss(self):
        self._active_ax_id = None
        if self._tip:
            try:
                self._tip.destroy()
            except Exception:
                pass
            self._tip = None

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
        organism_patterns=["acinetobacter calcoaceticus-baumannii complex", "acinetobacter baumannii",],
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


@dataclass
class ClassificationMetrics:
    auroc: Optional[float] = None
    auprc: Optional[float] = None
    sensitivity: Optional[float] = None
    specificity: Optional[float] = None
    f1: Optional[float] = None
    ppv: Optional[float] = None
    npv: Optional[float] = None
    n_validation: int = 0
    n_outbreaks: int = 0
    n_non_outbreaks: int = 0
    outbreak_threshold: float = 0.0
    calibrated_threshold: Optional[float] = None
    is_valid: bool = False
    val_y_true: Optional[np.ndarray] = None
    val_y_scores: Optional[np.ndarray] = None
    val_y_true_t2: Optional[np.ndarray] = None
    val_y_scores_t2: Optional[np.ndarray] = None
    val_y_true_t3: Optional[np.ndarray] = None
    val_y_scores_t3: Optional[np.ndarray] = None
    scores_are_probabilities: bool = False
    val_time_indices: Optional[List[int]] = None
    val_outbreak_thresholds_per_step: Optional[List[float]] = None
    val_decision_thresholds_per_step: Optional[List[float]] = None
    feature_stability: Optional[Dict[str, float]] = None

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
    val_outbreak_pred: Optional[np.ndarray] = None
    val_outbreak_true: Optional[np.ndarray] = None
    val_outbreak_prob: Optional[np.ndarray] = None
    val_outbreak_true_t2: Optional[np.ndarray] = None
    val_outbreak_prob_t2: Optional[np.ndarray] = None
    val_outbreak_true_t3: Optional[np.ndarray] = None
    val_outbreak_prob_t3: Optional[np.ndarray] = None
    val_time_indices: Optional[List[int]] = None
    val_outbreak_thresholds_per_step: Optional[List[float]] = None
    val_prob_thresholds_per_step: Optional[List[float]] = None
    val_prob_direct_ml_expert: Optional[np.ndarray] = None
    val_prob_ml_informed_ee_expert: Optional[np.ndarray] = None
    val_prob_baseline_ee_expert: Optional[np.ndarray] = None
    val_prob_static_composite: Optional[np.ndarray] = None
    ensembler_t1: Optional[Any] = None
    ensembler_t2: Optional[Any] = None
    ensembler_t3: Optional[Any] = None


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
            mu = ml_predictions + lam * y_lag1
            mu = np.clip(mu, 1e-6, None)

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
        if res.success:
            self.lambda_ = res.x
        else:
            self.lambda_ = 0.0

        return self

    def predict(self, ml_prediction: float, y_lag1: float, threshold: float) -> dict:
        expected_cases = ml_prediction + (self.lambda_ * y_lag1)
        n = 1.0 / max(self.alpha_, 1e-6)
        p = n / (n + expected_cases)

        k_thresh = np.ceil(threshold)
        prob_outbreak = 1.0 - nbinom.cdf(k_thresh - 1, n, p)

        ci_lower = float(nbinom.ppf(0.025, n, p))
        ci_upper = float(nbinom.ppf(0.975, n, p))

        return {
            "expected_cases": expected_cases,
            "prob_outbreak": prob_outbreak,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "lambda_used": self.lambda_,
            "alpha_used": self.alpha_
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
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if n_pos < self.min_class_count or n_neg < self.min_class_count:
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
        w = w / np.sum(w)
        w = np.maximum(w, 1e-4)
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
        brier_frac = max(self.brier_blend_min,
                         self.brier_blend_init / np.sqrt(n_rounds))
        blended = (1.0 - brier_frac) * w_auc + brier_frac * w_brier
        return blended / np.sum(blended)

    def combine(self, expert_probs: np.ndarray) -> float:
        w = self.weights()
        p = np.clip(np.asarray(expert_probs, dtype=float), 1e-4, 1.0 - 1e-4)
        logits = np.log(p / (1.0 - p))
        combined_logit = float(np.dot(w, logits))
        combined_logit = np.clip(combined_logit, -30.0, 30.0)
        return float(1.0 / (1.0 + np.exp(-combined_logit)))

    def update(self, expert_probs: np.ndarray, outcome: int) -> None:
        expert_probs = np.asarray(expert_probs, dtype=float)
        losses = (expert_probs - float(outcome)) ** 2
        self.log_w_brier = self.log_w_brier - self.brier_eta * losses
        self.log_w_brier = self.log_w_brier - np.max(self.log_w_brier)
        self.hist_scores.append(expert_probs.copy())
        self.hist_labels.append(int(outcome))

@dataclass
class MDROSpecificConfig:
    learning_rate: Optional[float] = None
    max_depth: Optional[int] = None
    n_estimators: Optional[int] = None
    outbreak_z_score: Optional[float] = None
    outbreak_rolling_window: Optional[int] = None
    outbreak_min_floor: Optional[float] = None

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
    SOLVAR_EE_ML_BLEND_MIN_W: float = 0.05
    SOLVAR_EE_ML_BLEND_MAX_W: float = 0.95
    SOLVAR_EE_PARAM_SMOOTHING: float = 0.35
    SOLVAR_HEDGE_AUROC_ETA: float = 6.0
    SOLVAR_HEDGE_BRIER_ETA: float = 0.5
    SOLVAR_HEDGE_MIN_WEIGHT: float = 0.01
    SOLVAR_HEDGE_MIN_CLASS_COUNT: int = 2
    SOLVAR_HEDGE_BRIER_BLEND_INIT: float = 0.30
    SOLVAR_HEDGE_BRIER_BLEND_MIN: float = 0.03
    ML_TARGET_MIN_RECALL: float = 0.60
    ANOMALY_CONTAMINATION: float = 0.08
    DROP_INCOMPLETE_PERIOD: bool = True
    BG_PRIMARY: str = "#080c20"
    BG_SECONDARY: str = "#0f1129"
    BG_CARD: str = "#111538"
    GRID_COLOR: str = "#1a1e42"
    TEXT_PRIMARY: str = "#e2e8f0"
    TEXT_SECONDARY: str = "#94a3b8"
    TEXT_MUTED: str = "#475569"
    POSITIVE_COLOR: str = "#22c55e"
    NEGATIVE_COLOR: str = "#ef4444"
    NEUTRAL_COLOR: str = "#64748b"
    EXCLUDED_COLUMNS: Set[str] = field(default_factory=lambda: {
        'PatientType', 'Specimen', 'Ward', 'Hospital', 'Organism',
        'PatientHosp', 'HN', 'MRN', 'PatientID', 'PatientKey',
        'RptReadyDate', 'IsolateID', 'Bed', 'AdmDate', 'DischargeDate',
        'LastWard', 'LastBed', 'Unit',
        'Dest', 'LOS', 'CollectDate', 'AcquiredHr', 'LabNo',
        'TestCode', 'TestDesc', 'NewCase', 'OrganismSeq', 'PerformHosp',
        'RequestHosp', 'source_file', 'upload_timestamp', 'exposed_wards',
    })
    SPARKLINE_MAX_POINTS: int = 26
    OUTBREAK_Z_SCORE: float = 1.0
    OUTBREAK_ROLLING_WINDOW: int = 26
    OUTBREAK_MIN_FLOOR: float = 3.0
    WF_VALIDATION_FRACTION: float = 0.35
    WF_MIN_VALIDATION_POINTS: int = 5
    WF_MAX_EVAL_POINTS: int = 96
    WF_TARGET_SESSIONS: int = 96
    WF_MIN_TRAIN_FLOOR: int = 100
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
    INCLUDE_MULTIHORIZON: bool = True
    DEDUP_WINDOW_DAYS: int = 7
    CP_WINDOW_DAYS: int = 7
    ML_DECAY_HALF_LIFE_RATIO: float = 0.35
    EE_LAMBDA_UPPER_BOUND: float = 3.0
    RUN_SENSITIVITY_DEDUP: bool = False
    RUN_SENSITIVITY_OUTBREAK_THR: bool = False
    RUN_SENSITIVITY_DECAY: bool = False
    RUN_SENSITIVITY_CORR: bool = False
    RUN_SENSITIVITY_EE_BOUNDS: bool = False
    RUN_SENSITIVITY_ENSEMBLE_ABLATION: bool = False

    mdro_overrides: Dict[str, "MDROSpecificConfig"] = field(default_factory=dict)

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
        escaped = [re.escape(p) for p in patterns]
        regex = "|".join(escaped)
        return org_series.str.contains(regex, na=False, regex=True)

    def _map_drugs_to_columns(self, definition: "MDRODefinition") -> List[str]:
        matched: List[str] = []
        used: Set[str] = set()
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
            is_r = df[col].astype(str).str.upper().str.strip().eq("R")
            resistant_count += is_r.astype(int)

        if definition.resistance_mode == "any":
            drug_mask = resistant_count >= 1
        elif definition.resistance_mode == "count":
            drug_mask = resistant_count >= definition.min_resistant_classes
        else:
            drug_mask = resistant_count >= 1

        return flag_mask | drug_mask if definition.special_flags else drug_mask

    def _apply_deduplication(self, cases_df: pd.DataFrame) -> pd.DataFrame:
        if cases_df.empty:
            cases_df["is_incident"] = pd.Series(dtype=bool)
            return cases_df

        df = (cases_df.sort_values(["patient_key", "mdro_type", "date"]).reset_index(drop=True))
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
        empty_cols = [
            "date", "patient_key", "hn", "ward", "bed",
            "organism", "mdro_type", "mdro_name", "los",
            "sex", "age", "specialty",
            "is_incident",
        ]
        empty_result = pd.DataFrame(columns=empty_cols)

        if df.empty:
            return empty_result

        self._detect_abx_columns(df)

        date_col = "RptReadyDate"
        if date_col not in df.columns:
            logger.warning(f"Date column '{date_col}' not found.")
            return empty_result

        work = df.copy()
        work["_parsed_date"] = pd.to_datetime(work[date_col], errors="coerce")
        work = work.dropna(subset=["_parsed_date"])
        work["_org_lower"] = work["Organism"].astype(str).str.strip().str.lower()
        work = work[work["_org_lower"].ne("") & work["_org_lower"].ne("nan")]

        if work.empty:
            return empty_result

        all_records: List[pd.DataFrame] = []

        for mdro_key, defn in MDRO_REGISTRY.items():
            org_mask = self._build_organism_mask(work["_org_lower"], defn.organism_patterns)
            res_mask = self._build_resistance_mask(work, defn)
            combined = org_mask & res_mask
            matched = work.loc[combined]

            if matched.empty:
                continue

            pk_col = (
                matched["PatientKey"].astype(str)
                if "PatientKey" in matched.columns
                else (matched["HN"].astype(str) if "HN" in matched.columns
                      else pd.Series("", index=matched.index))
            )

            records = pd.DataFrame({
                "date": matched["_parsed_date"].values,
                "patient_key": pk_col.values,
                "hn": (matched["HN"].astype(str).values if "HN" in matched.columns
                       else np.full(len(matched), "")),
                "ward": (matched["Ward"].astype(str).values if "Ward" in matched.columns
                         else np.full(len(matched), "")),
                "bed": (matched["Bed"].astype(str).values if "Bed" in matched.columns
                        else np.full(len(matched), "")),
                "organism": matched["Organism"].astype(str).values,
                "mdro_type": mdro_key,
                "mdro_name": defn.display_name,
                "sex": (matched["Sex"].astype(str).values if "Sex" in matched.columns
                        else np.full(len(matched), "")),
                "age": (pd.to_numeric(matched["Age"], errors="coerce").values
                        if "Age" in matched.columns
                        else np.full(len(matched), np.nan)),
                "specialty": (matched["Specialty"].astype(str).values
                              if "Specialty" in matched.columns
                              else np.full(len(matched), "")),
                "los": (pd.to_numeric(matched["LOS"], errors="coerce").values
                        if "LOS" in matched.columns
                        else np.full(len(matched), np.nan)),
            })
            all_records.append(records)

        if not all_records:
            return empty_result

        result = pd.concat(all_records, ignore_index=True)
        result["date"] = pd.to_datetime(result["date"])
        result.sort_values("date", inplace=True)
        result.reset_index(drop=True, inplace=True)
        result = self._apply_deduplication(result)
        return result

    @staticmethod
    def compute_colonization_pressure(
            cases_df: pd.DataFrame, freq: str = "D",
            window_days: int = 7, ward_filter: Optional[str] = None,
            max_date: Optional[pd.Timestamp] = None,
    ) -> Dict[str, pd.DataFrame]:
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

            incident_daily = (
                subset[subset["is_incident"]]
                .groupby(subset.loc[subset["is_incident"], "date"].dt.normalize())
                .size()
                .reindex(date_range, fill_value=0)
            )

            los_daily = (
                subset[subset["is_incident"]]
                .groupby(subset.loc[subset["is_incident"], "date"].dt.normalize())["los"]
                .mean()
                .reindex(date_range)
            )
            los_daily = los_daily.ffill().bfill().fillna(14.0)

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

            combined = pd.DataFrame({
                "date": date_range,
                "incident_cases": incident_daily.values,
                "colonization_pressure": cp,
                "exposed_wards": ew,
                "mean_los": los_daily.values,
            })

            if freq != "D":
                combined = (
                    combined.set_index("date")
                    .resample(freq)
                    .agg({
                        "incident_cases": "sum",
                        "colonization_pressure": "mean",
                        "exposed_wards": "max",
                        "mean_los": "mean"
                    })
                    .reset_index()
                )

            results[mdro_key] = combined

        return results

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
        upper = middle + num_std * std
        lower = np.maximum(middle - num_std * std, 0)
        return middle, upper, lower

    @staticmethod
    def is_sparse(data: np.ndarray, zero_frac_threshold: float = 0.80, min_nonzero: int = 5) -> bool:
        if len(data) == 0:
            return True
        nonzero = np.count_nonzero(data)
        zero_frac = 1.0 - nonzero / len(data)
        return zero_frac > zero_frac_threshold or nonzero < min_nonzero

    @staticmethod
    def compute_beta_t(incident_cases: np.ndarray,
                       colonization_pressure: np.ndarray) -> np.ndarray:
        cp_safe = np.maximum(colonization_pressure.astype(float), 1.0)
        return incident_cases.astype(float) / cp_safe

    @staticmethod
    def compute_all_indicators(data: np.ndarray, config: "DashboardConfig",
                               colonization_pressure: Optional[np.ndarray] = None) -> Dict[str, Any]:
        results: Dict[str, Any] = {"raw": data}
        sparse = TimeSeriesEngine.is_sparse(data)
        results["is_sparse"] = sparse

        results["sma_short"] = TimeSeriesEngine.sma(data, config.SMA_SHORT)
        results["sma_long"] = TimeSeriesEngine.sma(data, config.SMA_LONG)
        results["ema"] = TimeSeriesEngine.ema(data, config.EMA_SPAN)

        bb_mid, bb_up, bb_low = TimeSeriesEngine.bollinger_bands(data, config.BOLLINGER_PERIOD, config.BOLLINGER_STD)
        results["bb_middle"] = bb_mid; results["bb_upper"] = bb_up; results["bb_lower"] = bb_low

        if colonization_pressure is not None and len(colonization_pressure) == len(data):
            results["beta_t"] = TimeSeriesEngine.compute_beta_t(data, colonization_pressure)
            results["colonization_pressure"] = colonization_pressure
        else:
            results["beta_t"] = None;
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

class SOLVARPipeline:
    FORECAST_QUANTILES: Tuple[float, ...] = (0.10, 0.50, 0.90)
    MIN_NONZERO_HURDLE: int = 10
    MIN_NONZERO_REGRESSOR: int = 5

    def __init__(self, config: "DashboardConfig"):
        self.config = config
        self._wf_cache: Dict[str, Dict[str, Any]] = {}

    def _create_tweedie_estimator(self, n_estimators: int = 50,
                                  max_depth: int = 2,
                                  learning_rate: float = 0.05,
                                  force_continuous: bool = False):
        # NOTE(naming): the XGBoost branch below uses objective='reg:squarederror'
        # (conditional-mean), not a true Tweedie/Poisson-deviance objective.
        # Name kept as-is to avoid touching call sites; comment only.
        if HAS_XGB:
            return XGBRegressor(
                n_estimators=n_estimators, max_depth=max_depth,
                learning_rate=learning_rate, subsample=0.7,
                colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=1.0,
                random_state=42, verbosity=0,
                objective='reg:squarederror',
            )
        return GradientBoostingRegressor(
            loss='quantile', alpha=0.5,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=0.7,
            random_state=42,
        )

    @staticmethod
    def _create_quantile_estimator(quantile: float, n_estimators: int = 50,
                                   max_depth: int = 2,
                                   learning_rate: float = 0.05):
        return GradientBoostingRegressor(
            loss='quantile', alpha=quantile,
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=0.7,
            random_state=42,
        )

    def _build_feature_matrix(self, ts: pd.DataFrame,
                              all_ts: Dict[str, pd.DataFrame],
                              mdro_key: str) -> Tuple[pd.DataFrame, str]:
        df = ts.copy()
        n = len(df)
        cp_vals = df["colonization_pressure"].values.astype(float)
        ic_vals = df["incident_cases"].values.astype(float)

        cp_safe = np.maximum(cp_vals, 1.0)
        df["beta_t"] = ic_vals / cp_safe
        _n_nonzero = int(np.sum(df["beta_t"].values > 0))
        n_eff = max(_n_nonzero, int(n * 0.5))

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
            df[f"roll_mean_beta_{roll_win}"] = (
                beta_shifted.rolling(roll_win, min_periods=2).mean()
            )
            df[f"roll_std_beta_{roll_win}"] = (
                beta_shifted.rolling(roll_win, min_periods=2).std().fillna(0)
            )

            if 2 < n:
                df["lag_count_2"] = df["incident_cases"].shift(2)

            if "colonization_pressure" in df.columns:
                df["cp_change"] = df["colonization_pressure"].diff(1).shift(1)

                if n_eff >= 120:
                    if 4 < n:
                        df["lag_beta_4"] = df["beta_t"].shift(4)

                    beta_shifted = df["beta_t"].shift(1)
                    df["roll_mean_beta_7"] = beta_shifted.rolling(7, min_periods=3).mean()
                    df["roll_max_beta_7"] = beta_shifted.rolling(7, min_periods=3).max()
                    _inline_ic_mean = float(np.mean(ic_vals)) if np.any(ic_vals > 0) else 0.01
                    _inline_ic_var = (float(np.var(ic_vals, ddof=1))
                                      if len(ic_vals) > 1 else _inline_ic_mean)
                    _inline_odi = _inline_ic_var / max(_inline_ic_mean, 0.01)

                    if _inline_odi >= 3.0:
                        ic_lagged = df["incident_cases"].shift(1)
                        short_ema = ic_lagged.ewm(span=4, min_periods=1).mean()
                        long_ema = ic_lagged.ewm(span=12, min_periods=1).mean()
                        df["ratio_short_long"] = short_ema / long_ema.clip(lower=0.01)
                    else:
                        logger.debug(
                            f"{mdro_key}: ratio_short_long excluded "
                            f"(inline ODI={_inline_odi:.2f} < 3.0)"
                        )

                    if "colonization_pressure" in df.columns:
                        for cp_lag in [2, 3]:
                            if cp_lag < n:
                                df[f"lag_cp_{cp_lag}"] = df["colonization_pressure"].shift(cp_lag)

                if n >= 60 and "date" in df.columns:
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
    def _select_features_lasso(
            X: np.ndarray,
            y: np.ndarray,
            feature_names: List[str],
            max_features: int,
            min_features: int = 5,
    ) -> Tuple[List[int], List[str]]:
        min_features = min(min_features, max_features)
        from sklearn.linear_model import LassoCV, RidgeCV
        from sklearn.preprocessing import StandardScaler
        from sklearn.exceptions import ConvergenceWarning

        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)

        n_splits = min(3, max(2, len(X) // 10))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=ConvergenceWarning)
                lasso = LassoCV(
                    cv=tscv, max_iter=50000, tol=1e-3, random_state=42,
                    n_jobs=1, eps=1e-3, n_alphas=50,
                )
                lasso.fit(X_sc, y)
            coef_abs = np.abs(lasso.coef_)
            nonzero_mask = coef_abs > 1e-8
            n_selected = int(np.sum(nonzero_mask))
            logger.debug(
                f"LassoCV α={lasso.alpha_:.4e}, selected {n_selected}/{X.shape[1]}"
            )
        except Exception as e:
            logger.debug(f"LassoCV failed ({e}); falling back to Ridge.")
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
            top_k = min(max_features, X.shape[1])
            selected_idx = sorted(np.argsort(coef_abs)[-top_k:].tolist())
        elif n_selected > max_features:
            nonzero_indices = np.where(nonzero_mask)[0]
            top_k = min(max_features, len(nonzero_indices))
            sorted_by_coef = nonzero_indices[
                np.argsort(coef_abs[nonzero_indices])[-top_k:]
            ]
            selected_idx = sorted(sorted_by_coef.tolist())
        else:
            selected_idx = sorted(np.where(nonzero_mask)[0].tolist())

        if len(selected_idx) < min_features:
            top_k = min(min_features, X.shape[1])
            selected_idx = sorted(np.argsort(coef_abs)[-top_k:].tolist())

        selected_names = [feature_names[i] for i in selected_idx]
        return selected_idx, selected_names

    @staticmethod
    def _get_correlation_pruned_indices(
            X: np.ndarray,
            y: np.ndarray,
            feature_names: List[str],
            corr_threshold: float = 0.95,
    ) -> Tuple[List[int], List[str], List[str]]:

        if X.shape[1] <= 1:
            return list(range(X.shape[1])), list(feature_names), []

        try:
            X_df = pd.DataFrame(X, columns=feature_names)
            corr_abs = X_df.corr().abs().fillna(0.0)
            upper = corr_abs.where(
                np.triu(np.ones(corr_abs.shape), k=1).astype(bool)
            )

            y_ser = pd.Series(y).astype(float)
            target_scores: Dict[str, float] = {}
            for i, name in enumerate(feature_names):
                xv = pd.Series(X[:, i]).astype(float)
                if xv.nunique(dropna=True) <= 1:
                    target_scores[name] = 0.0
                else:
                    c = xv.corr(y_ser)
                    target_scores[name] = abs(float(c)) if pd.notna(c) else 0.0

            to_drop: Set[str] = set()

            for col in upper.columns:
                high_corr_rows = upper.index[upper[col] >= corr_threshold].tolist()
                for row_name in high_corr_rows:
                    if row_name in to_drop or col in to_drop:
                        continue

                    row_score = target_scores.get(row_name, 0.0)
                    col_score = target_scores.get(col, 0.0)

                    if row_score < col_score:
                        to_drop.add(row_name)
                    elif col_score < row_score:
                        to_drop.add(col)
                    else:
                        to_drop.add(sorted([row_name, col])[1])

            keep_idx = [
                i for i, name in enumerate(feature_names)
                if name not in to_drop
            ]
            keep_names = [feature_names[i] for i in keep_idx]
            drop_names = [name for name in feature_names if name in to_drop]

            if not keep_idx and X.shape[1] > 0:
                keep_idx = [0]
                keep_names = [feature_names[0]]
                drop_names = feature_names[1:]

            return keep_idx, keep_names, drop_names

        except Exception as e:
            logger.debug(f"Correlation pruning failed: {e}")
            return list(range(X.shape[1])), list(feature_names), []

    def _train_multistep_hurdle_models(
            self,
            X: np.ndarray,
            beta_t: np.ndarray,
            X_last: np.ndarray,
            forecast_periods: int,
            colonization_pressure: np.ndarray = None,
            n_estimators: int = 50,
            max_depth: int = 2,
            learning_rate: float = 0.05,
    ) -> Tuple[Dict[str, np.ndarray], Any]:

        n = len(beta_t)
        q_preds: Dict[str, np.ndarray] = {
            f"q{int(q * 100)}": np.zeros(forecast_periods)
            for q in self.FORECAST_QUANTILES
        }
        h1_median_model = None

        for h in range(1, forecast_periods + 1):
            if h >= n - self.MIN_NONZERO_REGRESSOR:
                last_beta = float(beta_t[-1]) if len(beta_t) > 0 else 0.0
                for q_key in q_preds:
                    q_preds[q_key][h - 1] = max(last_beta, 0.0)
                continue

            X_h = X[: n - h]
            y_h = beta_t[h: n]
            cp_h = colonization_pressure[: n - h] if colonization_pressure is not None else None

            valid = np.all(np.isfinite(X_h), axis=1) & np.isfinite(y_h)
            X_h = X_h[valid]
            y_h = y_h[valid]
            if cp_h is not None:
                cp_h = cp_h[valid]

            if len(X_h) < self.MIN_NONZERO_REGRESSOR:
                last_beta = float(beta_t[-1])
                for q_key in q_preds:
                    q_preds[q_key][h - 1] = max(last_beta, 0.0)
                continue

            y_binary = (y_h > 0).astype(int)
            n_positive = int(np.sum(y_binary))
            n_zero = len(y_binary) - n_positive

            if (n_positive >= self.MIN_NONZERO_HURDLE and n_zero >= 3):
                try:
                    base_weight = n_zero / n_positive if n_positive > 0 else 1.0
                    eff_samples = min(n_positive, 50)
                    adj_factor = np.clip(eff_samples / 20.0, 0.3, 1.0)
                    dynamic_weight = base_weight * adj_factor

                    if HAS_XGB:
                        from xgboost import XGBClassifier
                        clf = XGBClassifier(
                            n_estimators=max(n_estimators // 2, 20),
                            max_depth=max_depth,
                            learning_rate=learning_rate,
                            scale_pos_weight=dynamic_weight,
                            eval_metric='aucpr',
                            objective='binary:logistic',
                            random_state=42,
                            verbosity=0
                        )
                    else:
                        clf = LogisticRegression(
                            penalty='l2', C=1.0, class_weight='balanced',
                            max_iter=500, random_state=42, solver='lbfgs',
                        )

                    clf.fit(X_h, y_binary)
                    p_nonzero = float(
                        clf.predict_proba(X_last.reshape(1, -1))[0, 1]
                    )
                    p_nonzero = np.clip(p_nonzero, 0.0, 1.0)
                except Exception as e:
                    logger.debug(f"Hurdle classifier failed: {e}")
                    p_nonzero = n_positive / max(len(y_binary), 1)
            else:
                p_nonzero = (n_positive / max(len(y_binary), 1)
                             if n_positive < len(y_binary)
                             else 1.0)

            nonzero_mask = y_h > 0
            X_nz = X_h[nonzero_mask]
            y_nz = y_h[nonzero_mask]

            sample_weights = np.maximum(cp_h[nonzero_mask], 1.0) if cp_h is not None else None

            eff_ne = max(n_estimators // max(1, (h - 1) // 4), 20)

            if len(X_nz) >= self.MIN_NONZERO_REGRESSOR:
                for q in self.FORECAST_QUANTILES:
                    q_key = f"q{int(q * 100)}"
                    try:
                        if q == 0.50:
                            model = self._create_tweedie_estimator(
                                n_estimators=eff_ne,
                                max_depth=max_depth,
                                learning_rate=learning_rate,
                            )
                        else:
                            model = self._create_quantile_estimator(
                                quantile=q, n_estimators=eff_ne,
                                max_depth=max_depth,
                                learning_rate=learning_rate,
                            )

                        model.fit(X_nz, y_nz, sample_weight=sample_weights)
                        pred = float(
                            model.predict(X_last.reshape(1, -1))[0]
                        )
                        q_preds[q_key][h - 1] = max(p_nonzero * pred, 0.0)

                        if h == 1 and q == 0.50:
                            h1_median_model = model

                    except Exception as e:
                        logger.debug(f"h={h}, q={q}: {e}")
                        fallback = float(np.quantile(y_nz, q))
                        q_preds[q_key][h - 1] = max(
                            p_nonzero * fallback, 0.0
                        )
                        if h == 1 and q == 0.50:
                            h1_median_model = None
            else:
                if np.any(y_h > 0):
                    nz_vals = y_h[y_h > 0]
                    for q in self.FORECAST_QUANTILES:
                        q_key = f"q{int(q * 100)}"
                        fb = float(np.quantile(nz_vals, q))
                        q_preds[q_key][h - 1] = max(p_nonzero * fb, 0.0)
                else:
                    for q_key in q_preds:
                        q_preds[q_key][h - 1] = 0.0

        for i in range(forecast_periods):
            q10 = q_preds["q10"][i]
            q50 = q_preds["q50"][i]
            q90 = q_preds["q90"][i]
            q_preds["q10"][i] = min(q10, q50)
            q_preds["q90"][i] = max(q90, q50)

        return q_preds, h1_median_model

    @staticmethod
    def _extract_estimator(model):
        if hasattr(model, 'steps'):
            return model.steps[-1][1]
        if hasattr(model, 'best_estimator_'):
            return model.best_estimator_
        return model

    @staticmethod
    def _predictions_have_variance(y_scores: List[float],
                                   min_std: float = 0.01) -> bool:
        if len(y_scores) < 3:
            return False
        return float(np.std(y_scores)) > min_std

    @staticmethod
    def compute_shap_importance(model, X: np.ndarray,
                                feature_names: List[str]) -> Optional[pd.DataFrame]:
        if not HAS_SHAP or model is None:
            return None
        try:
            explainer = shap.TreeExplainer(model)
            n = X.shape[0]
            if n > 200:
                sel = np.linspace(0, n - 1, 200).astype(int)
                X_bg = X[sel]
            else:
                X_bg = X
            sv = np.asarray(explainer.shap_values(X_bg))
            if sv.ndim == 3:
                sv = sv[0] if sv.shape[0] <= 2 else sv.mean(axis=0)
            mean_abs = np.mean(np.abs(sv), axis=0).ravel()
            if mean_abs.shape[0] != len(feature_names):
                return None
            return pd.DataFrame({
                "feature": feature_names,
                "importance": mean_abs,
            }).sort_values("importance", ascending=False)
        except Exception as e:
            logger.debug(f"SHAP importance computation failed: {e}")
            return None

    @staticmethod
    def generate_shap_explanation(model, X_last: np.ndarray,
                                  feature_names: List[str],
                                  top_k: int = 3) -> Optional[str]:
        if not HAS_SHAP or model is None:
            return None
        try:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_last.reshape(1, -1))[0]
            abs_sv = np.abs(sv)
            total = np.sum(abs_sv) + 1e-8
            top_idx = np.argsort(abs_sv)[-top_k:][::-1]
            parts: List[str] = []
            for idx in top_idx:
                name = feature_names[idx]
                direction = "↑" if sv[idx] > 0 else "↓"
                pct = abs_sv[idx] / total * 100
                parts.append(f"{name} {direction} ({pct:.0f}%)")
            return "Driven by: " + ", ".join(parts)
        except Exception as e:
            logger.debug(f"SHAP explanation failed: {e}")
            return None

    @staticmethod
    def _nb_outbreak_prob_array(mu: np.ndarray, alpha: float, threshold: float) -> np.ndarray:
        n_disp = 1.0 / max(alpha, 1e-6)
        mu_c = np.clip(np.asarray(mu, dtype=float), 1e-6, None)
        p = n_disp / (n_disp + mu_c)
        return 1.0 - nbinom.cdf(np.ceil(threshold) - 1, n_disp, p)

    @staticmethod
    def _compute_dynamic_outbreak_threshold(
            incident_cases: np.ndarray,
            z_score: float = 1.0,
            rolling_window: int = 26,
            min_floor: float = 4.0,
    ) -> float:
        n = len(incident_cases)
        if n < 3:
            return min_floor
        window = min(rolling_window, n)
        recent = incident_cases[-window:].astype(float)
        med = np.median(recent)
        mean_val = np.mean(recent)

        if med <= 3.0:
            pct_90 = float(np.percentile(recent, 90))
            threshold = max(pct_90, med * 2.5, min_floor)
            return threshold

        mad = np.median(np.abs(recent - med))
        robust_sigma = mad * 1.4826
        if robust_sigma == 0:
            robust_sigma = 0.5
        threshold = med + (z_score * robust_sigma)

        if mean_val > 0 and threshold < mean_val * 1.30:
            pct_80 = float(np.percentile(recent, 80))
            threshold = max(pct_80 * 1.15, med + 1.75 * robust_sigma, min_floor)

        pct_95 = float(np.percentile(recent, 95))
        if threshold > pct_95 and pct_95 > min_floor:
            threshold = pct_95

        return max(threshold, min_floor)

    @staticmethod
    def _select_train_only_threshold_with_recall_floor(
            y_true: np.ndarray,
            y_prob: np.ndarray,
            min_recall: float = 0.60,
            max_threshold: float = 0.35,
    ) -> float:
        if (len(y_true) < 8 or len(np.unique(y_true)) < 2 or len(np.unique(y_prob)) < 2):
            base_rate = float(np.mean(y_true)) if len(y_true) else 0.0
            return float(np.clip(base_rate + 0.05, 0.05, max_threshold))

        try:
            from sklearn.metrics import roc_curve, precision_recall_curve

            # --- Fix 6.4: enforce min_recall as an actual constraint ---
            # Step 1: among ROC thresholds with recall (tpr) >= min_recall,
            # pick the one maximizing Youden's J.
            best_j = -np.inf
            best_thr_j = None
            try:
                fpr, tpr, roc_thr = roc_curve(y_true, y_prob)
                youden = tpr - fpr
                for i, thr in enumerate(roc_thr):
                    if not np.isfinite(thr) or tpr[i] < min_recall:
                        continue
                    j = float(youden[i])
                    if j > best_j:
                        best_j = j
                        best_thr_j = float(thr)
            except Exception:
                best_thr_j = None

            # Step 2: among PR thresholds with recall >= min_recall,
            # pick the one maximizing F1 (fallback/alternative).
            best_f1 = -1.0
            best_thr_f1 = None
            try:
                precision, recall, pr_thr = precision_recall_curve(y_true, y_prob)
                for i, thr in enumerate(pr_thr):
                    p = float(precision[i])
                    r = float(recall[i])
                    if r < min_recall:
                        continue
                    denom = p + r
                    if denom <= 0:
                        continue
                    f1 = 2.0 * p * r / denom
                    if f1 > best_f1:
                        best_f1 = f1
                        best_thr_f1 = float(thr)
            except Exception:
                best_thr_f1 = None

            chosen = best_thr_j if best_thr_j is not None else best_thr_f1
            if chosen is not None:
                return float(np.clip(chosen, 0.05, max_threshold))

            # Step 3: min_recall is unreachable given this score distribution —
            # fall back to the original unconstrained Youden's J / F1 selection.
            best_j = -np.inf
            best_thr_j = None
            try:
                fpr, tpr, roc_thr = roc_curve(y_true, y_prob)
                youden = tpr - fpr
                for i, thr in enumerate(roc_thr):
                    if not np.isfinite(thr):
                        continue
                    j = float(youden[i])
                    if j > best_j:
                        best_j = j
                        best_thr_j = float(thr)
            except Exception:
                best_thr_j = None

            best_f1 = -1.0
            best_thr_f1 = None
            try:
                precision, recall, pr_thr = precision_recall_curve(y_true, y_prob)
                for i, thr in enumerate(pr_thr):
                    p = float(precision[i])
                    r = float(recall[i])
                    denom = p + r
                    if denom <= 0:
                        continue
                    f1 = 2.0 * p * r / denom
                    if f1 > best_f1:
                        best_f1 = f1
                        best_thr_f1 = float(thr)
            except Exception:
                best_thr_f1 = None

            chosen = best_thr_j if best_thr_j is not None else best_thr_f1
            if chosen is not None:
                return float(np.clip(chosen, 0.05, max_threshold))
        except Exception as e:
            logger.debug(f"Youden-J threshold selection failed: {e}")

        base_rate = float(np.mean(y_true)) if len(y_true) else 0.0
        return float(np.clip(base_rate + 0.05, 0.05, max_threshold))

    @staticmethod
    def _compute_classification_metrics(
            y_true: np.ndarray,
            y_scores: np.ndarray,
            y_pred_binary: np.ndarray,
            outbreak_threshold: float,
            avg_calibrated_threshold: float,
    ) -> "ClassificationMetrics":
        metrics = ClassificationMetrics()
        metrics.n_validation = len(y_true)
        metrics.n_outbreaks = int(np.sum(y_true == 1))
        metrics.n_non_outbreaks = int(np.sum(y_true == 0))
        metrics.outbreak_threshold = outbreak_threshold
        metrics.calibrated_threshold = avg_calibrated_threshold
        metrics.val_y_true = y_true.copy()
        metrics.val_y_scores = y_scores.copy()

        if metrics.n_validation < 3:
            return metrics

        unique_classes = np.unique(y_true)

        if len(unique_classes) == 2:
            try:
                tn, fp, fn, tp = confusion_matrix(y_true, y_pred_binary, labels=[0, 1]).ravel()
                metrics.sensitivity = float(tp) / max(tp + fn, 1)
                metrics.specificity = float(tn) / max(tn + fp, 1)
                metrics.ppv = float(tp) / max(tp + fp, 1)
                metrics.npv = float(tn) / max(tn + fn, 1)
            except Exception:
                pass
        elif len(unique_classes) == 1:
            if unique_classes[0] == 1:
                tp = int(np.sum(y_pred_binary == 1))
                fn = int(np.sum(y_pred_binary == 0))
                metrics.sensitivity = float(tp) / max(tp + fn, 1)
                metrics.ppv = 1.0
            else:
                tn = int(np.sum(y_pred_binary == 0))
                fp = int(np.sum(y_pred_binary == 1))
                metrics.specificity = float(tn) / max(tn + fp, 1)
                metrics.npv = 1.0

        try:
            metrics.f1 = float(sklearn_f1_score(y_true, y_pred_binary, zero_division=0))
        except Exception:
            pass

        if len(unique_classes) == 2 and len(np.unique(y_scores)) > 1:
            try:
                metrics.auroc = float(roc_auc_score(y_true, y_scores))
                metrics.auprc = float(average_precision_score(y_true, y_scores))
            except Exception:
                pass

        metrics.is_valid = (
                    metrics.n_validation >= 5 and (metrics.n_outbreaks >= 1 or metrics.n_non_outbreaks >= 1))
        return metrics

    def _fit_direct_binary_classifier(
            self,
            X_train: np.ndarray,
            y_binary: np.ndarray,
            sample_weight: np.ndarray,
            X_test: np.ndarray,
            odi: float,
    ) -> Tuple[Optional[float], Optional[np.ndarray], Optional[np.ndarray]]:
        n_rows = X_train.shape[0]
        if n_rows < 8:
            return None, None, None
        if len(np.unique(y_binary)) < 2:
            rate = float(np.mean(y_binary)) if len(y_binary) else 0.0
            return rate, None, y_binary
        if odi < 3.0:
            n_est, lr, mcw, gamma, reg_alpha = 20, 0.01, 7, 0.5, 2.0
        elif odi < 6.0:
            n_est, lr, mcw, gamma, reg_alpha = 60, 0.03, 3, 0.15, 0.5
        else:
            n_est, lr, mcw, gamma, reg_alpha = 100, 0.03, 3, 0.1, 0.0
        n_pos = int(np.sum(y_binary == 1))
        n_neg = int(np.sum(y_binary == 0))
        if n_pos < 3 or not HAS_XGB:
            clf = LogisticRegression(
                penalty="l2", C=0.5, class_weight="balanced",
                max_iter=2000, random_state=42, solver="lbfgs")
        else:
            from xgboost import XGBClassifier
            spw = float(n_neg / max(n_pos, 1))
            clf = XGBClassifier(
                n_estimators=n_est, max_depth=2, learning_rate=lr,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=mcw,
                gamma=gamma, reg_alpha=reg_alpha, scale_pos_weight=spw,
                objective="binary:logistic", eval_metric="aucpr",
                random_state=42, verbosity=0)
        try:
            clf.fit(X_train, y_binary, sample_weight=sample_weight)
            p_test = float(np.clip(float(clf.predict_proba(X_test)[0, 1]), 0.0, 1.0))
            p_train = clf.predict_proba(X_train)[:, 1]
        except Exception:
            return None, None, None
        return p_test, p_train, y_binary

    def _adaptive_blend_weight(self, y_train: np.ndarray,
                               p_train_a: Optional[np.ndarray],
                               p_train_b: Optional[np.ndarray]) -> float:
        default = 0.5
        if p_train_a is None or p_train_b is None:
            return default
        if len(np.unique(y_train)) < 2:
            return default
        try:
            auc_a = roc_auc_score(y_train, p_train_a)
            auc_b = roc_auc_score(y_train, p_train_b)
        except Exception:
            return default
        lo = float(getattr(self.config, "SOLVAR_EE_ML_BLEND_MIN_W", 0.05))
        hi = float(getattr(self.config, "SOLVAR_EE_ML_BLEND_MAX_W", 0.95))
        if auc_a < 0.5 <= auc_b:
            return lo
        if auc_b < 0.5 <= auc_a:
            return hi
        skill_a = max(auc_a - 0.5, 0.02)
        skill_b = max(auc_b - 0.5, 0.02)
        w = skill_a / (skill_a + skill_b)
        return float(np.clip(w, lo, hi))

    def _walk_forward_evaluate(
            self,
            feat_df: pd.DataFrame,
            feature_cols: List[str],
            target_col: str,
            incident_cases: np.ndarray,
            *,
            outbreak_z_score: Optional[float] = None,
            outbreak_rolling_window: Optional[int] = None,
            outbreak_min_floor: Optional[float] = None,
    ) -> "ClassificationMetrics":
        from sklearn.feature_selection import VarianceThreshold
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import RobustScaler

        effective_z = (outbreak_z_score if outbreak_z_score is not None else self.config.OUTBREAK_Z_SCORE)
        effective_rw = (
            outbreak_rolling_window if outbreak_rolling_window is not None else self.config.OUTBREAK_ROLLING_WINDOW)
        effective_mf = (outbreak_min_floor if outbreak_min_floor is not None else self.config.OUTBREAK_MIN_FLOOR)

        n = len(feat_df)
        min_train = max(self.config.ML_MIN_DATA_POINTS, 15,
                        int(getattr(self.config, "WF_MIN_TRAIN_FLOOR", 100)))
        target_sessions = int(getattr(self.config, "WF_TARGET_SESSIONS", 48))
        val_start = max(min_train, n - target_sessions)

        if val_start >= n - self.config.WF_MIN_VALIDATION_POINTS:
            return ClassificationMetrics()

        X_all = feat_df[feature_cols].values
        feature_names_all = list(feature_cols)

        if X_all.shape[1] > 0 and val_start / X_all.shape[1] < 5:
            return ClassificationMetrics()

        val_window = n - val_start
        effective_step = max(1, val_window // self.config.WF_MAX_EVAL_POINTS)

        y_true_list, y_score_list, y_pred_binary_list = [], [], []
        y_true_t2, y_score_t2, y_true_t3, y_score_t3 = [], [], [], []
        decision_thresholds_used, outbreak_thresholds_used, time_indices_list = [], [], []
        feature_selection_counts = {}
        total_folds = 0

        for t in range(val_start, n, effective_step):
            if t >= n: break

            X_train_full = X_all[:t]
            X_test_full = X_all[t: t + 1]
            y_train_counts = incident_cases[:t]

            _med_train_count = float(np.median(y_train_counts))
            _nz_train_frac = float(np.mean(y_train_counts > 0))
            _is_sparse_target = (_med_train_count <= 3.0 or _nz_train_frac < 0.70)
            _train_mean_wf = float(np.mean(y_train_counts))
            _train_var_wf = (float(np.var(y_train_counts, ddof=1)) if len(y_train_counts) > 1 else _train_mean_wf)
            _train_odi_wf = _train_var_wf / max(_train_mean_wf, 0.01)

            if _is_sparse_target:
                _eff_abs_max = min(2, self.config.ML_ABSOLUTE_MAX_FEATURES)
            elif _train_odi_wf < 3.0:
                _eff_abs_max = 2
            elif _train_odi_wf < 6.0:
                _eff_abs_max = 4
            else:
                _eff_abs_max = min(6, self.config.ML_ABSOLUTE_MAX_FEATURES)

            max_features = min(max(int(t * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3), _eff_abs_max)
            if X_train_full.shape[1] > max_features or X_train_full.shape[1] > 5:
                try:
                    keep_idx, selected_names = self._select_features_lasso(
                        X_train_full, y_train_counts, feature_names_all, max_features,
                        min_features=min(3, max_features))
                    X_train = X_train_full[:, keep_idx]
                    X_test = X_test_full[:, keep_idx]
                    feature_subset_names = list(selected_names)
                except Exception:
                    X_train, X_test, feature_subset_names = X_train_full, X_test_full, list(feature_names_all)
            else:
                X_train, X_test, feature_subset_names = X_train_full, X_test_full, list(feature_names_all)

            total_folds += 1
            for fname in feature_subset_names:
                feature_selection_counts[fname] = feature_selection_counts.get(fname, 0) + 1

            try:
                _n_eff_corr = int(np.sum(y_train_counts > 0))
                _spf = _n_eff_corr / max(X_train.shape[1], 1)

                if hasattr(self.config, "SENSITIVITY_CORR_THR"):
                    _adaptive_corr_thr = float(self.config.SENSITIVITY_CORR_THR)
                else:
                    _adaptive_corr_thr = float(
                        np.clip(0.40 + _spf * 0.012, 0.55, self.config.ML_CORRELATION_PRUNE_THRESHOLD))

                keep_corr_idx, _, _ = self._get_correlation_pruned_indices(X_train, y_train_counts,
                                                                           feature_subset_names,
                                                                           corr_threshold=_adaptive_corr_thr)
                X_train, X_test = X_train[:, keep_corr_idx], X_test[:, keep_corr_idx]
            except Exception:
                pass

            outbreak_thr = self._compute_dynamic_outbreak_threshold(y_train_counts, z_score=effective_z,
                                                                    rolling_window=effective_rw,
                                                                    min_floor=effective_mf)
            outbreak_thresholds_used.append(outbreak_thr)

            y_train_binary = (y_train_counts >= outbreak_thr).astype(int)
            historical_outbreak_rate = float(np.mean(y_train_binary)) if len(y_train_binary) > 0 else 0.0
            base_prob_threshold = max(0.05, min(0.50, historical_outbreak_rate * 1.25 + 0.05))

            try:
                selector = VarianceThreshold(threshold=1e-5)
                X_train_sel = selector.fit_transform(X_train)
                X_test_sel = selector.transform(X_test)
                if X_train_sel.shape[1] == 0: raise ValueError("All features constant")

                scaler = RobustScaler()
                X_train_sc = scaler.fit_transform(X_train_sel)
                X_test_sc = scaler.transform(X_test_sel)

                idx = np.arange(len(y_train_binary), dtype=float)
                decay_ratio = getattr(self.config, "ML_DECAY_HALF_LIFE_RATIO", 0.35)
                half_life = max(len(idx) * decay_ratio, 1.0)
                sample_weight = 0.5 ** ((len(idx) - 1 - idx) / half_life)
                sample_weight = sample_weight * (len(sample_weight) / max(np.sum(sample_weight), 1e-8))

                if _train_odi_wf < 3.0:
                    _wf_n_est, _wf_lr, _wf_mcw, _wf_gamma, _wf_reg_alpha = 20, 0.01, 7, 0.5, 2.0
                elif _train_odi_wf < 6.0:
                    _wf_n_est, _wf_lr, _wf_mcw, _wf_gamma, _wf_reg_alpha = 60, 0.03, 3, 0.15, 0.5
                else:
                    _wf_n_est, _wf_lr, _wf_mcw, _wf_gamma, _wf_reg_alpha = 100, 0.03, 3, 0.1, 0.0

                def _fit_direct_horizon(shift: int):
                    n_rows = X_train_sc.shape[0]
                    if n_rows - shift < 8:
                        return None, None, None
                    X_tr_h = X_train_sc[: n_rows - shift]
                    y_tr_h = y_train_binary[shift: n_rows]
                    w_h = sample_weight[: n_rows - shift]
                    if len(np.unique(y_tr_h)) < 2:
                        rate = float(np.mean(y_tr_h)) if len(y_tr_h) else 0.0
                        return rate, None, y_tr_h
                    n_pos_h = int(np.sum(y_tr_h == 1))
                    n_neg_h = int(np.sum(y_tr_h == 0))
                    if n_pos_h < 3 or not HAS_XGB:
                        clf_h = LogisticRegression(
                            penalty="l2", C=0.5, class_weight="balanced",
                            max_iter=2000, random_state=42, solver="lbfgs")
                    else:
                        from xgboost import XGBClassifier
                        spw_h = float(n_neg_h / max(n_pos_h, 1))
                        clf_h = XGBClassifier(
                            n_estimators=_wf_n_est, max_depth=2, learning_rate=_wf_lr,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=_wf_mcw,
                            gamma=_wf_gamma, reg_alpha=_wf_reg_alpha, scale_pos_weight=spw_h,
                            objective="binary:logistic", eval_metric="aucpr",
                            random_state=42, verbosity=0)
                    try:
                        clf_h.fit(X_tr_h, y_tr_h, sample_weight=w_h)
                        p_test = float(np.clip(
                            float(clf_h.predict_proba(X_test_sc)[0, 1]), 0.0, 1.0))
                        p_train = clf_h.predict_proba(X_tr_h)[:, 1]
                    except Exception:
                        return None, None, None
                    return p_test, p_train, y_tr_h

                if len(np.unique(y_train_binary)) < 2:
                    prob = historical_outbreak_rate
                    prob_t2 = historical_outbreak_rate
                    prob_t3 = historical_outbreak_rate
                    step_threshold = base_prob_threshold
                else:
                    prob, train_prob, y_tr_ref = _fit_direct_horizon(0)
                    if prob is None:
                        prob = historical_outbreak_rate
                    if getattr(self.config, "INCLUDE_MULTIHORIZON", True):
                        prob_t2, _, _ = _fit_direct_horizon(1)
                        if prob_t2 is None:
                            prob_t2 = prob
                        prob_t3, _, _ = _fit_direct_horizon(2)
                        if prob_t3 is None:
                            prob_t3 = prob_t2
                    else:
                        prob_t2 = prob
                        prob_t3 = prob

                    if train_prob is not None and y_tr_ref is not None:
                        recall_target = 0.30 if _train_odi_wf < 3.0 else (
                            max(0.50, self.config.ML_TARGET_MIN_RECALL - 0.10)
                            if historical_outbreak_rate >= 0.20
                            else self.config.ML_TARGET_MIN_RECALL)
                        try:
                            _train_auroc_est = float(roc_auc_score(y_tr_ref, train_prob))
                        except Exception:
                            _train_auroc_est = 0.5
                        _adaptive_max_thr = 0.50 if _train_auroc_est > 0.85 else (
                            0.42 if _train_auroc_est > 0.75 else 0.35)
                        step_threshold = self._select_train_only_threshold_with_recall_floor(
                            y_tr_ref, train_prob, min_recall=recall_target,
                            max_threshold=_adaptive_max_thr)
                    else:
                        step_threshold = base_prob_threshold

                decision_thresholds_used.append(step_threshold)
                pred_binary = 1 if prob >= step_threshold else 0
            except Exception as e:
                logger.debug(f"Walk-forward step failed: {e}")
                continue

            actual_cases_t = float(incident_cases[t]) if t < len(incident_cases) else 0.0
            actual_cases_t2 = float(incident_cases[t + 1]) if t + 1 < len(incident_cases) else np.nan
            actual_cases_t3 = float(incident_cases[t + 2]) if t + 2 < len(incident_cases) else np.nan

            y_true_list.append(1 if actual_cases_t >= outbreak_thr else 0)
            y_score_list.append(prob)
            y_pred_binary_list.append(pred_binary)

            if getattr(self.config, "INCLUDE_MULTIHORIZON", True):
                if not np.isnan(actual_cases_t2):
                    y_true_t2.append(1 if actual_cases_t2 >= outbreak_thr else 0)
                    y_score_t2.append(prob_t2)
                if not np.isnan(actual_cases_t3):
                    y_true_t3.append(1 if actual_cases_t3 >= outbreak_thr else 0)
                    y_score_t3.append(prob_t3)

            time_indices_list.append(t)

        if len(y_true_list) < 3 or not self._predictions_have_variance(y_score_list, min_std=0.001):
            return ClassificationMetrics()

        metrics = self._compute_classification_metrics(np.array(y_true_list), np.array(y_score_list),
                                                       np.array(y_pred_binary_list), float(
                np.mean(outbreak_thresholds_used)) if outbreak_thresholds_used else effective_mf, float(
                np.mean(decision_thresholds_used)) if decision_thresholds_used else 0.10)
        metrics.val_y_true_t2 = np.array(y_true_t2) if y_true_t2 else None
        metrics.val_y_scores_t2 = np.array(y_score_t2) if y_score_t2 else None
        metrics.val_y_true_t3 = np.array(y_true_t3) if y_true_t3 else None
        metrics.val_y_scores_t3 = np.array(y_score_t3) if y_score_t3 else None
        metrics.scores_are_probabilities = True
        metrics.val_time_indices = time_indices_list
        metrics.val_outbreak_thresholds_per_step = outbreak_thresholds_used
        metrics.val_decision_thresholds_per_step = decision_thresholds_used
        if total_folds > 0:
            metrics.feature_stability = {k: v / total_folds for k, v in feature_selection_counts.items()}
        return metrics

    @staticmethod
    def ee_forecast(ml_case_predictions: np.ndarray, y_last: float,
                    lambda_: float, forecast_periods: int) -> np.ndarray:

        expected_cases = np.zeros(forecast_periods)
        current_y = y_last

        for t in range(forecast_periods):
            nu_t = ml_case_predictions[t]
            mu_t = nu_t + lambda_ * current_y
            expected_cases[t] = mu_t
            current_y = mu_t

        return expected_cases

    def _walk_forward_ee_evaluate(
            self,
            feat_df: pd.DataFrame,
            feature_cols: List[str],
            target_col: str,
            incident_cases: np.ndarray,
            colonization_pressure: np.ndarray,
            *,
            outbreak_z_score: Optional[float] = None,
            outbreak_rolling_window: Optional[int] = None,
            outbreak_min_floor: Optional[float] = None,
            mdro_key: str = "",
            learning_rate: float = 0.05,
            max_depth: int = 2,
            n_estimators: int = 50,
            enable_ml_ensemble: bool = True,
    ) -> "EEEvaluationMetrics":
        from sklearn.preprocessing import StandardScaler
        metrics = EEEvaluationMetrics()

        effective_z = (outbreak_z_score if outbreak_z_score is not None else self.config.OUTBREAK_Z_SCORE)
        effective_rw = (
            outbreak_rolling_window if outbreak_rolling_window is not None else self.config.OUTBREAK_ROLLING_WINDOW)
        effective_mf = (outbreak_min_floor if outbreak_min_floor is not None else self.config.OUTBREAK_MIN_FLOOR)

        n = len(feat_df)
        min_train = max(self.config.ML_MIN_DATA_POINTS, 15,
                        int(getattr(self.config, "WF_MIN_TRAIN_FLOOR", 100)))
        target_sessions = int(getattr(self.config, "WF_TARGET_SESSIONS", 48))
        val_start = max(min_train, n - target_sessions)

        if val_start >= n - self.config.WF_MIN_VALIDATION_POINTS:
            return metrics

        X_all = feat_df[feature_cols].values
        feature_names_all = list(feature_cols)
        beta_t_all = feat_df[target_col].values.astype(float)

        val_window = n - val_start
        effective_step = max(1, val_window // self.config.WF_MAX_EVAL_POINTS)

        actual_cases_list, predicted_cases_list = [], []
        outbreak_true_list, outbreak_prob_list, outbreak_pred_list = [], [], []
        outbreak_true_t2, outbreak_prob_t2, outbreak_true_t3, outbreak_prob_t3 = [], [], [], []
        outbreak_thresholds_used, prob_thresholds_used, time_indices_list = [], [], []
        lambda_history, alpha_history = [], []
        expert_ml_trace, expert_feat_ee_trace, expert_naive_ee_trace = [], [], []
        expert_static_composite_trace = []

        _auroc_eta = float(getattr(self.config, "SOLVAR_HEDGE_AUROC_ETA", 6.0))
        _brier_eta = float(getattr(self.config, "SOLVAR_HEDGE_BRIER_ETA", 0.5))
        _min_w = float(getattr(self.config, "SOLVAR_HEDGE_MIN_WEIGHT", 0.05))
        _min_cls = int(getattr(self.config, "SOLVAR_HEDGE_MIN_CLASS_COUNT", 2))
        _brier_blend_init = float(getattr(self.config, "SOLVAR_HEDGE_BRIER_BLEND_INIT", 0.30))
        _brier_blend_min = float(getattr(self.config, "SOLVAR_HEDGE_BRIER_BLEND_MIN", 0.03))
        ensembler_t1 = OnlineExpertEnsembler(3, eta=_auroc_eta, brier_eta=_brier_eta,
                                             min_weight=_min_w, min_class_count=_min_cls,
                                             brier_blend_init=_brier_blend_init,
                                             brier_blend_min=_brier_blend_min)
        ensembler_t2 = OnlineExpertEnsembler(3, eta=_auroc_eta, brier_eta=_brier_eta,
                                             min_weight=_min_w, min_class_count=_min_cls,
                                             brier_blend_init=_brier_blend_init,
                                             brier_blend_min=_brier_blend_min)
        ensembler_t3 = OnlineExpertEnsembler(3, eta=_auroc_eta, brier_eta=_brier_eta,
                                             min_weight=_min_w, min_class_count=_min_cls,
                                             brier_blend_init=_brier_blend_init,
                                             brier_blend_min=_brier_blend_min)

        # Fix 6.7: t+2/t+3 outcomes are not observable at the origin where the
        # forecast was made. Defer ensembler_t2/t3 updates in a queue keyed by
        # the target period's row index, and release them only once the
        # walk-forward cutoff `t` has advanced past that index — i.e. only once
        # that period is genuinely part of the training past.
        _pending_t2_updates: List[Tuple[int, np.ndarray, int]] = []
        _pending_t3_updates: List[Tuple[int, np.ndarray, int]] = []

        for t in range(val_start, n, effective_step):
            if t >= n: break

            if enable_ml_ensemble:
                _still_pending_t2 = []
                for _tgt_idx, _exp, _out in _pending_t2_updates:
                    if _tgt_idx < t:
                        ensembler_t2.update(_exp, _out)
                    else:
                        _still_pending_t2.append((_tgt_idx, _exp, _out))
                _pending_t2_updates = _still_pending_t2

                _still_pending_t3 = []
                for _tgt_idx, _exp, _out in _pending_t3_updates:
                    if _tgt_idx < t:
                        ensembler_t3.update(_exp, _out)
                    else:
                        _still_pending_t3.append((_tgt_idx, _exp, _out))
                _pending_t3_updates = _still_pending_t3

            X_train_full = X_all[:t]
            X_test_full = X_all[t: t + 1]
            y_train_beta = np.maximum(beta_t_all[:t], 0.0)
            y_train_cases = incident_cases[:t]

            _tr_mean = float(np.mean(y_train_cases))
            _tr_var = (float(np.var(y_train_cases, ddof=1))
                       if len(y_train_cases) > 1 else _tr_mean)
            _tr_odi = _tr_var / max(_tr_mean, 0.01)
            if _tr_odi < 3.0:
                _abs_cap = 4
            elif _tr_odi < 6.0:
                _abs_cap = 6
            else:
                _abs_cap = self.config.ML_ABSOLUTE_MAX_FEATURES
            _max_feat = min(
                max(int(t * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3), _abs_cap)

            if X_train_full.shape[1] > _max_feat or X_train_full.shape[1] > 5:
                try:
                    _keep_idx, _sel_names = self._select_features_lasso(
                        X_train_full, y_train_beta, feature_names_all, _max_feat,
                        min_features=min(3, _max_feat))
                    X_train = X_train_full[:, _keep_idx]
                    X_test = X_test_full[:, _keep_idx]
                    _fold_names = list(_sel_names)
                except Exception:
                    X_train, X_test, _fold_names = (
                        X_train_full, X_test_full, list(feature_names_all))
            else:
                X_train, X_test, _fold_names = (
                    X_train_full, X_test_full, list(feature_names_all))

            try:
                _corr_thr = (float(self.config.SENSITIVITY_CORR_THR)
                             if hasattr(self.config, "SENSITIVITY_CORR_THR")
                             else self.config.ML_CORRELATION_PRUNE_THRESHOLD)
                _keep_corr, _, _ = self._get_correlation_pruned_indices(
                    X_train, y_train_beta, _fold_names, corr_threshold=_corr_thr)
                X_train = X_train[:, _keep_corr]
                X_test = X_test[:, _keep_corr]
            except Exception:
                pass

            outbreak_thr = self._compute_dynamic_outbreak_threshold(
                y_train_cases, z_score=effective_z, rolling_window=effective_rw, min_floor=effective_mf)
            outbreak_thresholds_used.append(outbreak_thr)

            y_train_binary_tmp = (y_train_cases >= outbreak_thr).astype(int)
            base_rate = float(np.mean(y_train_binary_tmp)) if len(y_train_binary_tmp) else 0.0
            step_prob_thr = float(np.clip(base_rate * 1.25, 0.12, 0.45))
            prob_thresholds_used.append(step_prob_thr)

            try:
                scaler = StandardScaler()
                X_train_sc = scaler.fit_transform(X_train)
                X_test_sc = scaler.transform(X_test)

                cp_train_safe = np.maximum(colonization_pressure[:t], 1.0)
                cp_naive_scale = max(float(np.mean(cp_train_safe)), 1.0)
                idx = np.arange(len(y_train_beta), dtype=float)
                decay_ratio = getattr(self.config, "ML_DECAY_HALF_LIFE_RATIO", 0.35)
                half_life = max(len(idx) * decay_ratio, 1.0)
                time_decay_weight = 0.5 ** ((len(idx) - 1 - idx) / half_life)
                time_decay_weight = time_decay_weight * (len(time_decay_weight) / max(np.sum(time_decay_weight), 1e-8))
                combined_weights = cp_train_safe * time_decay_weight

                if enable_ml_ensemble:
                    p_ml_direct_t, p_train_ml_direct, _ = self._fit_direct_binary_classifier(
                        X_train_sc, y_train_binary_tmp, combined_weights, X_test_sc, _tr_odi)
                else:
                    p_ml_direct_t, p_train_ml_direct = None, None

                def _fit_hurdle_composite(X_tr, y_beta_tr, w_tr):
                    y_bin = (y_beta_tr > 0).astype(int)
                    n_pos = int(np.sum(y_bin))
                    n_neg = len(y_bin) - n_pos

                    clf = None
                    if (n_pos >= self.MIN_NONZERO_HURDLE and n_neg >= 3
                            and len(np.unique(y_bin)) == 2):
                        try:
                            if HAS_XGB:
                                from xgboost import XGBClassifier
                                spw = float(n_neg / max(n_pos, 1))
                                clf = XGBClassifier(
                                    n_estimators=max(n_estimators // 2, 20),
                                    max_depth=max_depth, learning_rate=learning_rate,
                                    subsample=0.8, colsample_bytree=0.8,
                                    scale_pos_weight=spw, objective="binary:logistic",
                                    eval_metric="aucpr", random_state=42, verbosity=0)
                            else:
                                clf = LogisticRegression(
                                    penalty="l2", C=1.0, class_weight="balanced",
                                    max_iter=500, random_state=42, solver="lbfgs")
                            clf.fit(X_tr, y_bin, sample_weight=w_tr)
                        except Exception:
                            clf = None

                    nz = y_beta_tr > 0
                    reg = self._create_tweedie_estimator(
                        n_estimators=n_estimators, max_depth=max_depth,
                        learning_rate=learning_rate)
                    if int(np.sum(nz)) >= self.MIN_NONZERO_REGRESSOR:
                        reg.fit(X_tr[nz], y_beta_tr[nz], sample_weight=w_tr[nz])
                    else:
                        reg.fit(X_tr, y_beta_tr, sample_weight=w_tr)

                    _emp_rate = n_pos / max(len(y_bin), 1)

                    def _predict(Xq):
                        mag = np.maximum(reg.predict(Xq), 0.0)
                        if clf is not None:
                            p = np.clip(clf.predict_proba(Xq)[:, 1], 0.0, 1.0)
                        else:
                            p = np.full(Xq.shape[0], _emp_rate, dtype=float)
                        return np.maximum(p * mag, 0.0)

                    return _predict

                predict_beta = _fit_hurdle_composite(
                    X_train_sc, y_train_beta, combined_weights)

                oos_beta = np.full(len(y_train_beta), np.nan, dtype=float)
                try:
                    _n_cv = min(3, max(2, len(y_train_beta) // 10))
                    for _tr_i, _te_i in TimeSeriesSplit(n_splits=_n_cv).split(X_train_sc):
                        if len(_tr_i) < self.MIN_NONZERO_REGRESSOR:
                            continue
                        _pf_oos = _fit_hurdle_composite(
                            X_train_sc[_tr_i], y_train_beta[_tr_i],
                            combined_weights[_tr_i])
                        oos_beta[_te_i] = np.maximum(_pf_oos(X_train_sc[_te_i]), 0.0)
                except Exception as _e_oos:
                    logger.debug(f"EE OOS β estimation failed at t={t}: {_e_oos}")

                _insample_beta = np.maximum(predict_beta(X_train_sc), 0.0)
                _nan_mask = ~np.isfinite(oos_beta)
                oos_beta[_nan_mask] = _insample_beta[_nan_mask]

                _naive_beta_const = (float(np.average(y_train_beta, weights=combined_weights))
                                     if np.sum(combined_weights) > 0
                                     else float(np.mean(y_train_beta)))
                _mse_feat = float(np.mean((oos_beta - y_train_beta) ** 2)) + 1e-8
                _mse_naive = float(np.mean((_naive_beta_const - y_train_beta) ** 2)) + 1e-8
                _w_feat = float(np.clip(_mse_naive / (_mse_feat + _mse_naive), 0.05, 0.95))
                oos_beta = _w_feat * oos_beta + (1.0 - _w_feat) * _naive_beta_const

                cp_train_lag = np.roll(cp_train_safe, 1)
                cp_train_lag[0] = cp_train_safe[0]
                train_nu = oos_beta * cp_train_lag
                y_lag1_train = np.roll(y_train_cases, shift=1)
                y_lag1_train[0] = 0
                ee_model = MLEndemicEpidemicModel()
                ee_model.optimization_upper_bound = float(
                    getattr(self.config, "EE_LAMBDA_UPPER_BOUND", 3.0))
                ee_model.fit(train_nu, y_train_cases, y_lag1_train)

                _smooth = float(getattr(self.config, "SOLVAR_EE_PARAM_SMOOTHING", 0.35))
                if lambda_history:
                    ee_model.lambda_ = _smooth * ee_model.lambda_ + (1 - _smooth) * lambda_history[-1]
                    ee_model.alpha_ = _smooth * ee_model.alpha_ + (1 - _smooth) * alpha_history[-1]
                lambda_history.append(ee_model.lambda_)
                alpha_history.append(ee_model.alpha_)

                if enable_ml_ensemble:
                    nu_naive_train = np.full(len(y_train_cases), _naive_beta_const) * cp_naive_scale
                    ee_model_naive = MLEndemicEpidemicModel()
                    ee_model_naive.optimization_upper_bound = float(
                        getattr(self.config, "EE_LAMBDA_UPPER_BOUND", 3.0))
                    ee_model_naive.fit(nu_naive_train, y_train_cases, y_lag1_train)

                try:
                    _n_ob_tr = int(np.sum(y_train_binary_tmp))
                    if _n_ob_tr >= 3:
                        _prob_tr = self._nb_outbreak_prob_array(
                            train_nu + ee_model.lambda_ * y_lag1_train,
                            ee_model.alpha_, outbreak_thr).astype(float)

                        _cal_probs_tr = _prob_tr
                        if enable_ml_ensemble:
                            _prob_tr_naive = self._nb_outbreak_prob_array(
                                nu_naive_train + ee_model_naive.lambda_ * y_lag1_train,
                                ee_model_naive.alpha_, outbreak_thr).astype(float)
                            _w_snap = ensembler_t1.weights()
                            if p_train_ml_direct is not None:
                                _cal_probs_tr = (_w_snap[0] * p_train_ml_direct
                                                 + _w_snap[1] * _prob_tr
                                                 + _w_snap[2] * _prob_tr_naive)
                            else:
                                _w2 = _w_snap[1:] / max(float(np.sum(_w_snap[1:])), 1e-8)
                                _cal_probs_tr = _w2[0] * _prob_tr + _w2[1] * _prob_tr_naive

                        try:
                            _train_auroc_est_ee = float(
                                roc_auc_score(y_train_binary_tmp, _cal_probs_tr))
                        except Exception:
                            _train_auroc_est_ee = 0.5
                        _adaptive_max_thr_ee = (0.50 if _train_auroc_est_ee > 0.85
                                                else 0.42 if _train_auroc_est_ee > 0.75
                        else 0.35)

                        if len(np.unique(_cal_probs_tr)) >= 3:
                            _new_thr = self._select_train_only_threshold_with_recall_floor(
                                y_train_binary_tmp.astype(int),
                                _cal_probs_tr,
                                min_recall=0.70,
                                max_threshold=_adaptive_max_thr_ee,
                            )
                            _new_thr = float(np.clip(_new_thr, 0.05, _adaptive_max_thr_ee))
                            step_prob_thr = _new_thr
                            prob_thresholds_used[-1] = _new_thr
                except Exception as _e_cal:
                    logger.debug(
                        f"EE recall-floor calibration failed at t={t}: {_e_cal}")

                beta_hat = max(_w_feat * float(predict_beta(X_test_sc)[0])
                               + (1.0 - _w_feat) * _naive_beta_const, 0.0)
                cp_t = float(colonization_pressure[t - 1]) if t - 1 >= 0 else 1.0
                nu_t = beta_hat * max(cp_t, 1.0)
                y_lag1_t = float(incident_cases[t - 1])

                ee_preds = ee_model.predict(nu_t, y_lag1_t, outbreak_thr)
                p_feat_t1 = float(np.clip(ee_preds["prob_outbreak"], 1e-3, 1 - 1e-3))

                experts_t1 = None
                _static_composite_t1 = np.nan
                if enable_ml_ensemble:
                    nu_naive_t = _naive_beta_const * cp_naive_scale
                    ee_preds_naive = ee_model_naive.predict(nu_naive_t, y_lag1_t, outbreak_thr)
                    p_naive_t1 = float(np.clip(ee_preds_naive["prob_outbreak"], 1e-3, 1 - 1e-3))
                    p_ml_t1 = (float(np.clip(p_ml_direct_t, 1e-3, 1 - 1e-3))
                               if p_ml_direct_t is not None else p_naive_t1)
                    experts_t1 = np.array([p_ml_t1, p_feat_t1, p_naive_t1])
                    expert_ml_trace.append(p_ml_t1)
                    expert_feat_ee_trace.append(p_feat_t1)
                    expert_naive_ee_trace.append(p_naive_t1)
                    try:
                        if p_train_ml_direct is not None:
                            _prob_tr_static = self._nb_outbreak_prob_array(
                                train_nu + ee_model.lambda_ * y_lag1_train,
                                ee_model.alpha_, outbreak_thr).astype(float)
                            _static_w = self._adaptive_blend_weight(
                                y_train_binary_tmp, _prob_tr_static, p_train_ml_direct)
                            _static_composite_t1 = float(
                                _static_w * p_feat_t1 + (1.0 - _static_w) * p_ml_t1)
                        else:
                            _static_composite_t1 = float(np.mean([p_feat_t1, p_ml_t1]))
                    except Exception:
                        _static_composite_t1 = float(np.mean([p_feat_t1, p_ml_t1]))
                    if not np.isfinite(_static_composite_t1):
                        _static_composite_t1 = float(np.mean([p_feat_t1, p_ml_t1]))
                    expert_static_composite_trace.append(_static_composite_t1)

                    ee_preds["prob_outbreak"] = ensembler_t1.combine(experts_t1)

                def _fit_direct_beta(shift: int):
                    n_rows = X_train_sc.shape[0]
                    if n_rows - shift < 8:
                        return None
                    y_h = np.maximum(beta_t_all[shift: t], 0.0)
                    w_h = combined_weights[: n_rows - shift]
                    try:
                        return _fit_hurdle_composite(
                            X_train_sc[: n_rows - shift], y_h, w_h)
                    except Exception:
                        return None

                def _fit_direct_ml_shift(shift: int):
                    n_rows = X_train_sc.shape[0]
                    if n_rows - shift < 8:
                        return None
                    y_bin_h = y_train_binary_tmp[shift: n_rows]
                    w_h = combined_weights[: n_rows - shift]
                    p_t, p_tr_h, _ = self._fit_direct_binary_classifier(
                        X_train_sc[: n_rows - shift], y_bin_h, w_h, X_test_sc, _tr_odi)
                    return p_t if p_tr_h is not None else None

                _do_mh = getattr(self.config, "INCLUDE_MULTIHORIZON", True)
                experts_t2 = experts_t3 = None
                if _do_mh:
                    predict_beta_t2 = _fit_direct_beta(1)
                    if predict_beta_t2 is not None:
                        beta_hat_t2 = max(_w_feat * float(predict_beta_t2(X_test_sc)[0])
                                          + (1.0 - _w_feat) * _naive_beta_const, 0.0)
                    else:
                        beta_hat_t2 = beta_hat
                    nu_t2 = beta_hat_t2 * max(cp_t, 1.0)
                    y_lag_t2 = max(float(ee_preds["expected_cases"]), 0.0)
                    ee_preds_t2 = ee_model.predict(nu_t2, y_lag_t2, outbreak_thr)
                    p_feat_t2 = float(np.clip(ee_preds_t2["prob_outbreak"], 1e-3, 1 - 1e-3))

                    predict_beta_t3 = _fit_direct_beta(2)
                    if predict_beta_t3 is not None:
                        beta_hat_t3 = max(_w_feat * float(predict_beta_t3(X_test_sc)[0])
                                          + (1.0 - _w_feat) * _naive_beta_const, 0.0)
                    else:
                        beta_hat_t3 = beta_hat_t2
                    nu_t3 = beta_hat_t3 * max(cp_t, 1.0)
                    y_lag_t3 = max(float(ee_preds_t2["expected_cases"]), 0.0)
                    ee_preds_t3 = ee_model.predict(nu_t3, y_lag_t3, outbreak_thr)
                    p_feat_t3 = float(np.clip(ee_preds_t3["prob_outbreak"], 1e-3, 1 - 1e-3))

                    if enable_ml_ensemble:
                        nu_naive_t2 = _naive_beta_const * cp_naive_scale
                        y_lag_naive_t2 = max(float(ee_preds_naive["expected_cases"]), 0.0)
                        ee_preds_naive_t2 = ee_model_naive.predict(nu_naive_t2, y_lag_naive_t2, outbreak_thr)
                        p_naive_t2 = float(np.clip(ee_preds_naive_t2["prob_outbreak"], 1e-3, 1 - 1e-3))

                        nu_naive_t3 = _naive_beta_const * cp_naive_scale
                        y_lag_naive_t3 = max(float(ee_preds_naive_t2["expected_cases"]), 0.0)
                        ee_preds_naive_t3 = ee_model_naive.predict(nu_naive_t3, y_lag_naive_t3, outbreak_thr)
                        p_naive_t3 = float(np.clip(ee_preds_naive_t3["prob_outbreak"], 1e-3, 1 - 1e-3))

                        p_ml_direct_t2 = _fit_direct_ml_shift(1)
                        p_ml_direct_t3 = _fit_direct_ml_shift(2)
                        p_ml_t2 = (float(np.clip(p_ml_direct_t2, 1e-3, 1 - 1e-3))
                                   if p_ml_direct_t2 is not None else p_naive_t2)
                        p_ml_t3 = (float(np.clip(p_ml_direct_t3, 1e-3, 1 - 1e-3))
                                   if p_ml_direct_t3 is not None else p_naive_t3)

                        experts_t2 = np.array([p_ml_t2, p_feat_t2, p_naive_t2])
                        experts_t3 = np.array([p_ml_t3, p_feat_t3, p_naive_t3])
                        ee_preds_t2["prob_outbreak"] = ensembler_t2.combine(experts_t2)
                        ee_preds_t3["prob_outbreak"] = ensembler_t3.combine(experts_t3)
                else:
                    ee_preds_t2 = None
                    ee_preds_t3 = None

                actual_case = float(incident_cases[t]) if t < len(incident_cases) else 0.0
                actual_case_t2 = float(incident_cases[t + 1]) if t + 1 < len(incident_cases) else np.nan
                actual_case_t3 = float(incident_cases[t + 2]) if t + 2 < len(incident_cases) else np.nan

                actual_outbreak = 1 if actual_case >= outbreak_thr else 0
                pred_outbreak = 1 if ee_preds["prob_outbreak"] >= step_prob_thr else 0

                actual_cases_list.append(actual_case)
                predicted_cases_list.append(ee_preds["expected_cases"])
                outbreak_true_list.append(actual_outbreak)
                outbreak_prob_list.append(ee_preds["prob_outbreak"])
                outbreak_pred_list.append(pred_outbreak)

                if enable_ml_ensemble and experts_t1 is not None:
                    ensembler_t1.update(experts_t1, actual_outbreak)

                if _do_mh and ee_preds_t2 is not None and not np.isnan(actual_case_t2):
                    outbreak_true_t2.append(1 if actual_case_t2 >= outbreak_thr else 0)
                    outbreak_prob_t2.append(ee_preds_t2["prob_outbreak"])
                    if enable_ml_ensemble and experts_t2 is not None:
                        _pending_t2_updates.append(
                            (t + 1, experts_t2, 1 if actual_case_t2 >= outbreak_thr else 0))
                if _do_mh and ee_preds_t3 is not None and not np.isnan(actual_case_t3):
                    outbreak_true_t3.append(1 if actual_case_t3 >= outbreak_thr else 0)
                    outbreak_prob_t3.append(ee_preds_t3["prob_outbreak"])
                    if enable_ml_ensemble and experts_t3 is not None:
                        _pending_t3_updates.append(
                            (t + 2, experts_t3, 1 if actual_case_t3 >= outbreak_thr else 0))

                time_indices_list.append(t)

            except Exception as e:
                logger.debug(f"EE walk-forward step {t} failed: {e}")
                continue

        if len(actual_cases_list) < 3:
            return metrics

        actual_arr = np.array(actual_cases_list)
        predicted_arr = np.array(predicted_cases_list)
        true_outbreak_arr = np.array(outbreak_true_list)
        outbreak_prob_arr = np.array(outbreak_prob_list)

        try:
            metrics.rmse = float(np.sqrt(mean_squared_error(actual_arr, predicted_arr)))
            metrics.mae = float(mean_absolute_error(actual_arr, predicted_arr))
            if len(actual_arr) >= 3 and np.std(predicted_arr) > 1e-9 and np.std(actual_arr) > 1e-9:
                metrics.pearson_r = float(np.corrcoef(actual_arr, predicted_arr)[0, 1])
        except Exception:
            pass

        metrics.n_validation = len(true_outbreak_arr)
        metrics.n_outbreaks = int(np.sum(true_outbreak_arr == 1))
        metrics.n_non_outbreaks = int(np.sum(true_outbreak_arr == 0))

        if metrics.n_validation > 0:
            _val_prev = metrics.n_outbreaks / metrics.n_validation * 100
            logger.info(
                f"[{mdro_key}] Validation Outbreak Prevalence (Z={effective_z}): "
                f"{_val_prev:.1f}% ({metrics.n_outbreaks}/{metrics.n_validation})")
        metrics.outbreak_threshold = float(
            np.mean(outbreak_thresholds_used)) if outbreak_thresholds_used else effective_mf
        metrics.lambda_used = float(np.mean(lambda_history)) if lambda_history else 0.0
        metrics.alpha_used = float(np.mean(alpha_history)) if alpha_history else 0.0

        metrics.val_actual_cases = actual_arr
        metrics.val_predicted_cases = predicted_arr
        metrics.val_outbreak_true = true_outbreak_arr
        metrics.val_outbreak_prob = outbreak_prob_arr
        metrics.val_outbreak_pred = np.array(outbreak_pred_list, dtype=int)

        metrics.calibrated_threshold_ee = float(np.mean(prob_thresholds_used)) if prob_thresholds_used else 0.10
        unique_classes = np.unique(true_outbreak_arr)
        if len(unique_classes) >= 2 and len(np.unique(outbreak_prob_arr)) > 1:
            try:
                metrics.auroc_ee = float(roc_auc_score(true_outbreak_arr, outbreak_prob_arr))
                metrics.auprc_ee = float(average_precision_score(true_outbreak_arr, outbreak_prob_arr))
            except Exception:
                pass

        try:
            metrics.f1_ee = float(sklearn_f1_score(true_outbreak_arr, metrics.val_outbreak_pred, zero_division=0))
        except Exception:
            pass

        if len(unique_classes) == 2:
            try:
                tn, fp, fn, tp = confusion_matrix(true_outbreak_arr, metrics.val_outbreak_pred,
                                                  labels=[0, 1]).ravel()
                metrics.sensitivity_ee = float(tp) / max(tp + fn, 1)
                metrics.specificity_ee = float(tn) / max(tn + fp, 1)
                metrics.ppv_ee = float(tp) / max(tp + fp, 1)
                metrics.npv_ee = float(tn) / max(tn + fn, 1)
            except Exception:
                pass

        metrics.val_time_indices = time_indices_list
        metrics.val_outbreak_thresholds_per_step = outbreak_thresholds_used
        metrics.val_prob_thresholds_per_step = prob_thresholds_used
        metrics.is_valid = (metrics.n_validation >= 5 and metrics.rmse is not None)

        metrics.val_outbreak_true_t2 = np.array(outbreak_true_t2) if outbreak_true_t2 else None
        metrics.val_outbreak_prob_t2 = np.array(outbreak_prob_t2) if outbreak_prob_t2 else None
        metrics.val_outbreak_true_t3 = np.array(outbreak_true_t3) if outbreak_true_t3 else None
        metrics.val_outbreak_prob_t3 = np.array(outbreak_prob_t3) if outbreak_prob_t3 else None

        metrics.val_prob_direct_ml_expert = (
            np.array(expert_ml_trace) if expert_ml_trace else None)
        metrics.val_prob_ml_informed_ee_expert = (
            np.array(expert_feat_ee_trace) if expert_feat_ee_trace else None)
        metrics.val_prob_baseline_ee_expert = (
            np.array(expert_naive_ee_trace) if expert_naive_ee_trace else None)
        metrics.val_prob_static_composite = (
            np.array(expert_static_composite_trace) if expert_static_composite_trace else None)

        if enable_ml_ensemble:
            for _tgt_idx, _exp, _out in _pending_t2_updates:
                if _tgt_idx < n:
                    ensembler_t2.update(_exp, _out)
            for _tgt_idx, _exp, _out in _pending_t3_updates:
                if _tgt_idx < n:
                    ensembler_t3.update(_exp, _out)
        metrics.ensembler_t1 = ensembler_t1
        metrics.ensembler_t2 = ensembler_t2
        metrics.ensembler_t3 = ensembler_t3

        return metrics

    def _fit_hurdle_predict_fn(self, X_tr, y_beta_tr, w_tr,
                               n_estimators: int, max_depth: int, learning_rate: float):

        y_bin = (y_beta_tr > 0).astype(int)
        n_pos = int(np.sum(y_bin))
        n_neg = len(y_bin) - n_pos

        clf = None
        if (n_pos >= self.MIN_NONZERO_HURDLE and n_neg >= 3
                and len(np.unique(y_bin)) == 2):
            try:
                if HAS_XGB:
                    from xgboost import XGBClassifier
                    clf = XGBClassifier(
                        n_estimators=max(n_estimators // 2, 20),
                        max_depth=max_depth, learning_rate=learning_rate,
                        subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=float(n_neg / max(n_pos, 1)),
                        objective="binary:logistic", eval_metric="aucpr",
                        random_state=42, verbosity=0)
                else:
                    clf = LogisticRegression(
                        penalty="l2", C=1.0, class_weight="balanced",
                        max_iter=500, random_state=42, solver="lbfgs")
                clf.fit(X_tr, y_bin, sample_weight=w_tr)
            except Exception:
                clf = None

        nz = y_beta_tr > 0
        reg = self._create_tweedie_estimator(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate)
        if int(np.sum(nz)) >= self.MIN_NONZERO_REGRESSOR:
            reg.fit(X_tr[nz], y_beta_tr[nz], sample_weight=w_tr[nz])
        else:
            reg.fit(X_tr, y_beta_tr, sample_weight=w_tr)

        _emp_rate = n_pos / max(len(y_bin), 1)

        def _predict(Xq):
            mag = np.maximum(reg.predict(Xq), 0.0)
            p = (np.clip(clf.predict_proba(Xq)[:, 1], 0.0, 1.0)
                 if clf is not None
                 else np.full(Xq.shape[0], _emp_rate, dtype=float))
            return np.maximum(p * mag, 0.0)

        return _predict

    def _compute_prospective_solvar_probabilities(
            self, feat_df, feature_cols, target_col, incident_cases,
            colonization_pressure, *, horizon=3,
            outbreak_z_score=None, outbreak_rolling_window=None,
            outbreak_min_floor=None, learning_rate=0.05, max_depth=2,
            n_estimators=50, ee_metrics=None):

        if not HAS_SKLEARN:
            return None
        from sklearn.preprocessing import StandardScaler

        n = len(feat_df)
        if n < max(self.config.ML_MIN_DATA_POINTS, 20) or horizon < 1:
            return None

        eff_z = outbreak_z_score if outbreak_z_score is not None else self.config.OUTBREAK_Z_SCORE
        eff_rw = outbreak_rolling_window if outbreak_rolling_window is not None else self.config.OUTBREAK_ROLLING_WINDOW
        eff_mf = outbreak_min_floor if outbreak_min_floor is not None else self.config.OUTBREAK_MIN_FLOOR

        try:
            X_all = feat_df[feature_cols].values
            feature_names = list(feature_cols)
            y_cases = np.asarray(incident_cases, dtype=float)
            y_beta = np.maximum(feat_df[target_col].values.astype(float), 0.0)
            cp = np.asarray(colonization_pressure, dtype=float)

            outbreak_thr = self._compute_dynamic_outbreak_threshold(
                y_cases, z_score=eff_z, rolling_window=eff_rw, min_floor=eff_mf)
            y_binary = (y_cases >= outbreak_thr).astype(int)
            base_rate = float(np.mean(y_binary)) if len(y_binary) else 0.0

            _tr_mean = float(np.mean(y_cases))
            _tr_var = float(np.var(y_cases, ddof=1)) if len(y_cases) > 1 else _tr_mean
            _tr_odi = _tr_var / max(_tr_mean, 0.01)

            if _tr_odi < 3.0:   _abs_cap = 4
            elif _tr_odi < 6.0: _abs_cap = 6
            else:               _abs_cap = self.config.ML_ABSOLUTE_MAX_FEATURES
            _max_feat = min(max(int(n * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3), _abs_cap)

            X_sel = X_all
            if X_sel.shape[1] > _max_feat or X_sel.shape[1] > 5:
                try:
                    _keep, _names = self._select_features_lasso(
                        X_sel, y_beta, feature_names, _max_feat,
                        min_features=min(3, _max_feat))
                    X_sel = X_sel[:, _keep]; feature_names = list(_names)
                except Exception:
                    pass
            try:
                _keepc, _, _ = self._get_correlation_pruned_indices(
                    X_sel, y_beta, feature_names,
                    corr_threshold=self.config.ML_CORRELATION_PRUNE_THRESHOLD)
                X_sel = X_sel[:, _keepc]
            except Exception:
                pass

            scaler = StandardScaler()
            X_sc = scaler.fit_transform(X_sel)
            X_last = X_sc[-1:]

            cp_safe = np.maximum(cp, 1.0)
            cp_last = float(cp_safe[-1])
            cp_naive_scale = max(float(np.mean(cp_safe)), 1.0)

            idx = np.arange(n, dtype=float)
            decay_ratio = getattr(self.config, "ML_DECAY_HALF_LIFE_RATIO", 0.35)
            half_life = max(n * decay_ratio, 1.0)
            w_time = 0.5 ** ((n - 1 - idx) / half_life)
            w_time = w_time * (len(w_time) / max(np.sum(w_time), 1e-8))
            combined_weights = cp_safe * w_time

            _naive_beta_const = (float(np.average(y_beta, weights=combined_weights))
                                 if np.sum(combined_weights) > 0 else float(np.mean(y_beta)))

            # Feature-vs-naive blend weight (OOS-MSE), mirroring walk-forward
            _w_feat = 0.5
            oos_beta = np.full(n, _naive_beta_const, dtype=float)
            try:
                _oos = np.full(n, np.nan, dtype=float)
                _n_cv = min(3, max(2, n // 10))
                for _tri, _tei in TimeSeriesSplit(n_splits=_n_cv).split(X_sc):
                    if len(_tri) < self.MIN_NONZERO_REGRESSOR:
                        continue
                    _pf = self._fit_hurdle_predict_fn(
                        X_sc[_tri], y_beta[_tri], combined_weights[_tri],
                        n_estimators, max_depth, learning_rate)
                    _oos[_tei] = np.maximum(_pf(X_sc[_tei]), 0.0)
                _insample = np.maximum(self._fit_hurdle_predict_fn(
                    X_sc, y_beta, combined_weights,
                    n_estimators, max_depth, learning_rate)(X_sc), 0.0)
                _nan = ~np.isfinite(_oos)
                _oos[_nan] = _insample[_nan]
                oos_beta = _oos
                _mse_feat = float(np.mean((oos_beta - y_beta) ** 2)) + 1e-8
                _mse_naive = float(np.mean((_naive_beta_const - y_beta) ** 2)) + 1e-8
                _w_feat = float(np.clip(_mse_naive / (_mse_feat + _mse_naive), 0.05, 0.95))
            except Exception:
                pass

            cp_lag = np.roll(cp_safe, 1); cp_lag[0] = cp_safe[0]
            y_lag1 = np.roll(y_cases, 1); y_lag1[0] = 0.0

            ee_model = MLEndemicEpidemicModel()
            ee_model.optimization_upper_bound = float(getattr(self.config, "EE_LAMBDA_UPPER_BOUND", 3.0))
            ee_model.fit(oos_beta * cp_lag, y_cases, y_lag1)

            ee_model_naive = MLEndemicEpidemicModel()
            ee_model_naive.optimization_upper_bound = float(getattr(self.config, "EE_LAMBDA_UPPER_BOUND", 3.0))
            ee_model_naive.fit(np.full(n, _naive_beta_const) * cp_naive_scale, y_cases, y_lag1)

            def _get_ens(j):
                attr = {0: "ensembler_t1", 1: "ensembler_t2", 2: "ensembler_t3"}.get(j)
                e = getattr(ee_metrics, attr, None) if (attr and ee_metrics is not None) else None
                if e is not None:
                    return e
                return OnlineExpertEnsembler(
                    3,
                    eta=float(getattr(self.config, "SOLVAR_HEDGE_AUROC_ETA", 6.0)),
                    brier_eta=float(getattr(self.config, "SOLVAR_HEDGE_BRIER_ETA", 0.5)),
                    min_weight=float(getattr(self.config, "SOLVAR_HEDGE_MIN_WEIGHT", 0.01)),
                    min_class_count=int(getattr(self.config, "SOLVAR_HEDGE_MIN_CLASS_COUNT", 2)),
                    brier_blend_init=float(getattr(self.config, "SOLVAR_HEDGE_BRIER_BLEND_INIT", 0.30)),
                    brier_blend_min=float(getattr(self.config, "SOLVAR_HEDGE_BRIER_BLEND_MIN", 0.03)))

            p_ml_list, p_ml_ee_list, p_ee_list, p_solvar_list, exp_cases_list = [], [], [], [], []
            y_lag_feat = float(y_cases[-1])
            y_lag_naive = float(y_cases[-1])

            for j in range(horizon):
                h = j + 1  # forecast distance in periods

                # Expert 1: direct ML classifier (t+h)
                p_ml_j = None
                try:
                    if n - h >= 8:
                        _p, _ptr, _ = self._fit_direct_binary_classifier(
                            X_sc[: n - h], y_binary[h: n],
                            combined_weights[: n - h], X_last, _tr_odi)
                        p_ml_j = _p if _ptr is not None else None
                except Exception:
                    p_ml_j = None

                # Expert 2: ML-informed EE (t+h)
                try:
                    if n - h >= 8:
                        _pfn = self._fit_hurdle_predict_fn(
                            X_sc[: n - h], y_beta[h: n],
                            combined_weights[: n - h],
                            n_estimators, max_depth, learning_rate)
                        beta_hat = max(_w_feat * float(_pfn(X_last)[0])
                                       + (1.0 - _w_feat) * _naive_beta_const, 0.0)
                    else:
                        beta_hat = _naive_beta_const
                except Exception:
                    beta_hat = _naive_beta_const

                pred_feat = ee_model.predict(beta_hat * max(cp_last, 1.0), y_lag_feat, outbreak_thr)
                p_ml_ee_j = float(np.clip(pred_feat["prob_outbreak"], 1e-3, 1 - 1e-3))
                exp_cases_j = float(max(pred_feat["expected_cases"], 0.0))

                # Expert 3: baseline EE (t+h)
                pred_naive = ee_model_naive.predict(
                    _naive_beta_const * cp_naive_scale, y_lag_naive, outbreak_thr)
                p_ee_j = float(np.clip(pred_naive["prob_outbreak"], 1e-3, 1 - 1e-3))

                if p_ml_j is None:
                    p_ml_j = p_ee_j
                p_ml_j = float(np.clip(p_ml_j, 1e-3, 1 - 1e-3))

                experts = np.array([p_ml_j, p_ml_ee_j, p_ee_j])
                p_solvar_j = float(_get_ens(j).combine(experts))

                p_ml_list.append(p_ml_j)
                p_ml_ee_list.append(p_ml_ee_j)
                p_ee_list.append(p_ee_j)
                p_solvar_list.append(p_solvar_j)
                exp_cases_list.append(exp_cases_j)

                y_lag_feat = exp_cases_j
                y_lag_naive = float(max(pred_naive["expected_cases"], 0.0))

            if ee_metrics is not None and getattr(ee_metrics, "val_prob_thresholds_per_step", None):
                decision_thr = float(ee_metrics.val_prob_thresholds_per_step[-1])
            elif ee_metrics is not None and getattr(ee_metrics, "calibrated_threshold_ee", None) is not None:
                decision_thr = float(ee_metrics.calibrated_threshold_ee)
            else:
                decision_thr = float(np.clip(base_rate * 1.25, 0.12, 0.45))

            return {
                "p_ml": p_ml_list, "p_ml_ee": p_ml_ee_list, "p_ee": p_ee_list,
                "p_solvar": p_solvar_list, "expected_cases": exp_cases_list,
                "decision_threshold": decision_thr,
                "outbreak_threshold": float(outbreak_thr),
                "base_rate": base_rate,
                "lambda_used": float(ee_model.lambda_),
                "alpha_used": float(ee_model.alpha_),
            }
        except Exception as e:
            logger.debug(f"Prospective SOLVAR probability computation failed: {e}")
            return None

    def _walk_forward_naive_evaluate(
            self,
            incident_cases: np.ndarray,
            *,
            outbreak_z_score: Optional[float] = None,
            outbreak_rolling_window: Optional[int] = None,
            outbreak_min_floor: Optional[float] = None,
    ) -> "ClassificationMetrics":
        effective_z = (outbreak_z_score if outbreak_z_score is not None else self.config.OUTBREAK_Z_SCORE)
        effective_rw = (
            outbreak_rolling_window if outbreak_rolling_window is not None else self.config.OUTBREAK_ROLLING_WINDOW)
        effective_mf = (outbreak_min_floor if outbreak_min_floor is not None else self.config.OUTBREAK_MIN_FLOOR)

        n = len(incident_cases)
        min_train = max(self.config.ML_MIN_DATA_POINTS, 15,
                        int(getattr(self.config, "WF_MIN_TRAIN_FLOOR", 100)))
        target_sessions = int(getattr(self.config, "WF_TARGET_SESSIONS", 48))
        val_start = max(min_train, n - target_sessions)

        if val_start >= n - self.config.WF_MIN_VALIDATION_POINTS:
            return ClassificationMetrics()

        val_window = n - val_start
        effective_step = max(1, val_window // self.config.WF_MAX_EVAL_POINTS)

        y_true_list, y_score_list, y_pred_binary_list = [], [], []
        y_true_t2, y_score_t2, y_true_t3, y_score_t3 = [], [], [], []
        outbreak_thresholds_used, time_indices_list = [], []

        for t in range(val_start, n, effective_step):
            if t >= n or t < 1: break

            outbreak_thr = self._compute_dynamic_outbreak_threshold(
                incident_cases[:t], z_score=effective_z, rolling_window=effective_rw, min_floor=effective_mf)
            outbreak_thresholds_used.append(outbreak_thr)

            pred_t1 = float(incident_cases[t - 1])
            pred_t2 = pred_t1
            pred_t3 = pred_t1

            actual_cases_t1 = float(incident_cases[t]) if t < len(incident_cases) else 0.0
            actual_cases_t2 = float(incident_cases[t + 1]) if t + 1 < len(incident_cases) else np.nan
            actual_cases_t3 = float(incident_cases[t + 2]) if t + 2 < len(incident_cases) else np.nan

            y_true_list.append(1 if actual_cases_t1 >= outbreak_thr else 0)
            y_score_list.append(pred_t1)
            y_pred_binary_list.append(1 if pred_t1 >= outbreak_thr else 0)

            if not np.isnan(actual_cases_t2):
                y_true_t2.append(1 if actual_cases_t2 >= outbreak_thr else 0)
                y_score_t2.append(pred_t2)
            if not np.isnan(actual_cases_t3):
                y_true_t3.append(1 if actual_cases_t3 >= outbreak_thr else 0)
                y_score_t3.append(pred_t3)

            time_indices_list.append(t)

        if len(y_true_list) < 3:
            return ClassificationMetrics()

        avg_outbreak_thr = float(np.mean(outbreak_thresholds_used)) if outbreak_thresholds_used else effective_mf
        metrics = self._compute_classification_metrics(
            np.array(y_true_list), np.array(y_score_list), np.array(y_pred_binary_list),
            avg_outbreak_thr, avg_outbreak_thr,
        )
        metrics.val_y_true_t2 = np.array(y_true_t2) if y_true_t2 else None
        metrics.val_y_scores_t2 = np.array(y_score_t2) if y_score_t2 else None
        metrics.val_y_true_t3 = np.array(y_true_t3) if y_true_t3 else None
        metrics.val_y_scores_t3 = np.array(y_score_t3) if y_score_t3 else None
        metrics.scores_are_probabilities = False
        metrics.val_time_indices = time_indices_list
        metrics.val_outbreak_thresholds_per_step = outbreak_thresholds_used
        metrics.val_decision_thresholds_per_step = outbreak_thresholds_used
        return metrics

    def _walk_forward_arima_evaluate(
            self,
            incident_cases: np.ndarray,
            *,
            outbreak_z_score: Optional[float] = None,
            outbreak_rolling_window: Optional[int] = None,
            outbreak_min_floor: Optional[float] = None,
    ) -> "ClassificationMetrics":
        if not HAS_STATSMODELS:
            return ClassificationMetrics()

        effective_z = (outbreak_z_score if outbreak_z_score is not None else self.config.OUTBREAK_Z_SCORE)
        effective_rw = (
            outbreak_rolling_window if outbreak_rolling_window is not None else self.config.OUTBREAK_ROLLING_WINDOW)
        effective_mf = (outbreak_min_floor if outbreak_min_floor is not None else self.config.OUTBREAK_MIN_FLOOR)

        n = len(incident_cases)
        min_train = max(self.config.ML_MIN_DATA_POINTS, 15,
                        int(getattr(self.config, "WF_MIN_TRAIN_FLOOR", 100)))
        target_sessions = int(getattr(self.config, "WF_TARGET_SESSIONS", 48))
        val_start = max(min_train, n - target_sessions)

        if val_start >= n - self.config.WF_MIN_VALIDATION_POINTS:
            return ClassificationMetrics()

        val_window = n - val_start
        effective_step = max(1, val_window // self.config.WF_MAX_EVAL_POINTS)

        y_true_list, y_score_list, y_pred_binary_list = [], [], []
        y_true_t2, y_score_t2, y_true_t3, y_score_t3 = [], [], [], []
        outbreak_thresholds_used, time_indices_list = [], []

        for t in range(val_start, n, effective_step):
            if t >= n or t < 1:
                break

            train_data = incident_cases[:t]
            outbreak_thr = self._compute_dynamic_outbreak_threshold(
                train_data, z_score=effective_z, rolling_window=effective_rw, min_floor=effective_mf)
            outbreak_thresholds_used.append(outbreak_thr)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = ARIMA(
                        train_data,
                        order=(1, 1, 1),
                        enforce_stationarity=False,
                        enforce_invertibility=False
                    )
                    res = model.fit()
                    fc = res.forecast(steps=3)
                    pred_t1 = max(0.0, float(np.asarray(fc)[0]))
                    pred_t2 = max(0.0, float(np.asarray(fc)[1]) if len(fc) > 1 else pred_t1)
                    pred_t3 = max(0.0, float(np.asarray(fc)[2]) if len(fc) > 2 else pred_t2)
            except Exception as e:
                pred_t1 = max(0.0, float(train_data[-1]) if len(train_data) else 0.0)
                pred_t2, pred_t3 = pred_t1, pred_t1

            actual_cases_t1 = float(incident_cases[t]) if t < len(incident_cases) else 0.0
            actual_cases_t2 = float(incident_cases[t + 1]) if t + 1 < len(incident_cases) else np.nan
            actual_cases_t3 = float(incident_cases[t + 2]) if t + 2 < len(incident_cases) else np.nan

            y_true_list.append(1 if actual_cases_t1 >= outbreak_thr else 0)
            y_score_list.append(pred_t1)
            y_pred_binary_list.append(1 if pred_t1 >= outbreak_thr else 0)

            if not np.isnan(actual_cases_t2):
                y_true_t2.append(1 if actual_cases_t2 >= outbreak_thr else 0)
                y_score_t2.append(pred_t2)
            if not np.isnan(actual_cases_t3):
                y_true_t3.append(1 if actual_cases_t3 >= outbreak_thr else 0)
                y_score_t3.append(pred_t3)

            time_indices_list.append(t)

        if len(y_true_list) < 3:
            return ClassificationMetrics()

        avg_outbreak_thr = float(np.mean(outbreak_thresholds_used)) if outbreak_thresholds_used else effective_mf
        metrics = self._compute_classification_metrics(
            np.array(y_true_list), np.array(y_score_list), np.array(y_pred_binary_list),
            avg_outbreak_thr, avg_outbreak_thr,
        )
        metrics.val_y_true_t2 = np.array(y_true_t2) if y_true_t2 else None
        metrics.val_y_scores_t2 = np.array(y_score_t2) if y_score_t2 else None
        metrics.val_y_true_t3 = np.array(y_true_t3) if y_true_t3 else None
        metrics.val_y_scores_t3 = np.array(y_score_t3) if y_score_t3 else None
        metrics.scores_are_probabilities = False
        metrics.val_time_indices = time_indices_list
        metrics.val_outbreak_thresholds_per_step = outbreak_thresholds_used
        metrics.val_decision_thresholds_per_step = outbreak_thresholds_used
        return metrics

    def _walk_forward_glm_evaluate(
            self,
            feat_df: pd.DataFrame,
            feature_cols: List[str],
            target_col: str,
            incident_cases: np.ndarray,
            *,
            outbreak_z_score: Optional[float] = None,
            outbreak_rolling_window: Optional[int] = None,
            outbreak_min_floor: Optional[float] = None,
    ) -> "ClassificationMetrics":
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import PoissonRegressor

        effective_z = (outbreak_z_score if outbreak_z_score is not None else self.config.OUTBREAK_Z_SCORE)
        effective_rw = (
            outbreak_rolling_window if outbreak_rolling_window is not None else self.config.OUTBREAK_ROLLING_WINDOW)
        effective_mf = (outbreak_min_floor if outbreak_min_floor is not None else self.config.OUTBREAK_MIN_FLOOR)

        n = len(feat_df)
        min_train = max(self.config.ML_MIN_DATA_POINTS, 15,
                        int(getattr(self.config, "WF_MIN_TRAIN_FLOOR", 100)))
        target_sessions = int(getattr(self.config, "WF_TARGET_SESSIONS", 48))
        val_start = max(min_train, n - target_sessions)

        if val_start >= n - self.config.WF_MIN_VALIDATION_POINTS:
            return ClassificationMetrics()

        X_all = feat_df[feature_cols].values
        y_all = incident_cases

        val_window = n - val_start
        effective_step = 1

        y_true_list, y_score_list, y_pred_binary_list = [], [], []
        y_true_t2, y_score_t2, y_true_t3, y_score_t3 = [], [], [], []
        outbreak_thresholds_used, time_indices_list = [], []

        for t in range(val_start, n, effective_step):
            if t >= n: break

            X_train = X_all[:t]
            X_test = X_all[t: t + 1]
            y_train = y_all[:t]

            outbreak_thr = self._compute_dynamic_outbreak_threshold(
                y_train, z_score=effective_z, rolling_window=effective_rw, min_floor=effective_mf)
            outbreak_thresholds_used.append(outbreak_thr)

            try:
                scaler = StandardScaler()
                X_train_sc = scaler.fit_transform(X_train)
                X_test_sc = scaler.transform(X_test)

                model = PoissonRegressor(alpha=1.0, max_iter=1000)
                model.fit(X_train_sc, y_train)

                pred_t1 = max(0.0, float(model.predict(X_test_sc)[0]))

                X_test_t2 = X_test.copy()
                if "lag_count_1" in feature_cols: X_test_t2[0, feature_cols.index("lag_count_1")] = pred_t1
                pred_t2 = max(0.0, float(model.predict(scaler.transform(X_test_t2))[0]))

                X_test_t3 = X_test_t2.copy()
                if "lag_count_1" in feature_cols: X_test_t3[0, feature_cols.index("lag_count_1")] = pred_t2
                pred_t3 = max(0.0, float(model.predict(scaler.transform(X_test_t3))[0]))

            except Exception:
                pred_t1 = max(0.0, float(np.mean(y_train)) if len(y_train) else 0.0)
                pred_t2, pred_t3 = pred_t1, pred_t1

            actual_cases_t1 = float(incident_cases[t]) if t < len(incident_cases) else 0.0
            actual_cases_t2 = float(incident_cases[t + 1]) if t + 1 < len(incident_cases) else np.nan
            actual_cases_t3 = float(incident_cases[t + 2]) if t + 2 < len(incident_cases) else np.nan

            y_true_list.append(1 if actual_cases_t1 >= outbreak_thr else 0)
            y_score_list.append(pred_t1)
            y_pred_binary_list.append(1 if pred_t1 >= outbreak_thr else 0)

            if not np.isnan(actual_cases_t2):
                y_true_t2.append(1 if actual_cases_t2 >= outbreak_thr else 0)
                y_score_t2.append(pred_t2)
            if not np.isnan(actual_cases_t3):
                y_true_t3.append(1 if actual_cases_t3 >= outbreak_thr else 0)
                y_score_t3.append(pred_t3)

            time_indices_list.append(t)

        if len(y_true_list) < 3:
            return ClassificationMetrics()

        avg_outbreak_thr = float(np.mean(outbreak_thresholds_used)) if outbreak_thresholds_used else effective_mf
        metrics = self._compute_classification_metrics(
            np.array(y_true_list), np.array(y_score_list), np.array(y_pred_binary_list),
            avg_outbreak_thr, avg_outbreak_thr,
        )
        metrics.val_y_true_t2 = np.array(y_true_t2) if y_true_t2 else None
        metrics.val_y_scores_t2 = np.array(y_score_t2) if y_score_t2 else None
        metrics.val_y_true_t3 = np.array(y_true_t3) if y_true_t3 else None
        metrics.val_y_scores_t3 = np.array(y_score_t3) if y_score_t3 else None
        metrics.scores_are_probabilities = False
        metrics.val_time_indices = time_indices_list
        metrics.val_outbreak_thresholds_per_step = outbreak_thresholds_used
        metrics.val_decision_thresholds_per_step = outbreak_thresholds_used
        return metrics

    def run(
            self,
            time_series: Dict[str, pd.DataFrame],
            indicators: Dict[str, Dict[str, Any]],
            forecast_periods: int,
            is_facility_wide: bool = True,
    ) -> Dict[str, Any]:
        if not HAS_SKLEARN:
            logger.warning("sklearn unavailable — skipping ML pipeline.")
            return {}

        ml_forecasts: Dict[str, np.ndarray] = {}
        ee_forecasts: Dict[str, np.ndarray] = {}
        feature_importances: Dict[str, pd.DataFrame] = {}
        cv_scores_all: Dict[str, Dict] = {}
        shap_explanations: Dict[str, Optional[str]] = {}
        classification_metrics_all: Dict[str, ClassificationMetrics] = {}
        quantile_forecasts: Dict[str, Dict[str, np.ndarray]] = {}
        lasso_selected_features: Dict[str, List[str]] = {}
        feature_correlation_matrices: Dict[str, pd.DataFrame] = {}
        beta_t_stats: Dict[str, Dict[str, float]] = {}
        ee_evaluation_all: Dict[str, "EEEvaluationMetrics"] = {}
        solvar_prob_forecasts: Dict[str, Dict[str, Any]] = {}
        standalone_ee_all: Dict[str, "EEEvaluationMetrics"] = {}
        naive_metrics_all: Dict[str, ClassificationMetrics] = {}
        arima_metrics_all: Dict[str, ClassificationMetrics] = {}
        glm_metrics_all: Dict[str, ClassificationMetrics] = {}

        for mdro_key, ts in time_series.items():
            if mdro_key.startswith("_"):
                continue
            override = self.config.mdro_overrides.get(
                mdro_key, MDROSpecificConfig()
            )
            ind = indicators.get(mdro_key, {})

            if ind.get("is_sparse", True):
                logger.debug(f"{mdro_key}: sparse — skipping ML.")
                continue

            cp = ind.get("colonization_pressure")
            if cp is None:
                if "incident_cases" in ts.columns:
                    incident = ts["incident_cases"].values.astype(float)
                else:
                    incident = ts["count"].values.astype(float)
                if len(incident) < self.config.ML_MIN_DATA_POINTS:
                    continue
                cp_arr = np.maximum(
                    pd.Series(incident).rolling(7, min_periods=1)
                    .sum().values, 1.0
                )
                cp = cp_arr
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

            feat_df, target_col = self._build_feature_matrix(
                ts_feat, time_series, mdro_key
            )
            feat_df = feat_df.replace([np.inf, -np.inf], np.nan).dropna()

            if len(feat_df) < self.config.ML_MIN_DATA_POINTS:
                continue

            exclude = {
                "date", "incident_cases", "colonization_pressure",
                "count", "beta_t", "exposed_wards", "mean_los",
            }
            feature_cols = [
                c for c in feat_df.columns if c not in exclude
            ]
            X = feat_df[feature_cols].values
            beta_t_arr = feat_df[target_col].values.astype(float)
            feature_names = list(feature_cols)
            original_feature_cols = list(feature_cols)

            if np.max(beta_t_arr) == 0:
                logger.info(f"{mdro_key}: all-zero β_t — skipping ML.")
                continue

            target_std = np.std(beta_t_arr)
            if target_std < 0.01:
                logger.info(
                    f"{mdro_key}: β_t variance too low "
                    f"(std={target_std:.4f}) — skipping ML."
                )
                continue

            beta_t_arr = np.maximum(beta_t_arr, 0.0)

            ic_arr = feat_df["incident_cases"].values.astype(float)
            cp_arr_stat = feat_df["colonization_pressure"].values.astype(float)
            beta_t_stats[mdro_key] = {
                "mean": float(np.mean(beta_t_arr)),
                "variance": float(np.var(beta_t_arr, ddof=1)),
                "median": float(np.median(beta_t_arr)),
                "q1": float(np.percentile(beta_t_arr, 25)),
                "q3": float(np.percentile(beta_t_arr, 75)),
                "zero_frac": float(
                    np.sum(beta_t_arr == 0) / max(len(beta_t_arr), 1)
                ),
                "n": len(beta_t_arr),
                "ic_mean": float(np.mean(ic_arr)),
                "ic_variance": float(np.var(ic_arr, ddof=1)),
                "ic_median": float(np.median(ic_arr)),
                "ic_q1": float(np.percentile(ic_arr, 25)),
                "ic_q3": float(np.percentile(ic_arr, 75)),
                "ic_zero_frac": float(
                    np.sum(ic_arr == 0) / max(len(ic_arr), 1)
                ),
                "cp_mean": float(np.mean(cp_arr_stat)),
                "cp_variance": float(np.var(cp_arr_stat, ddof=1)),
                "cp_median": float(np.median(cp_arr_stat)),
                "cp_q1": float(np.percentile(cp_arr_stat, 25)),
                "cp_q3": float(np.percentile(cp_arr_stat, 75)),
                "overdispersion_index": float(
                    np.var(ic_arr, ddof=1) / max(np.mean(ic_arr), 0.01)
                ),
            }

            _odi_for_cap = beta_t_stats[mdro_key].get(
                "overdispersion_index", 10.0
            )
            if _odi_for_cap < 3.0:
                _odi_feature_cap = 4
            elif _odi_for_cap < 6.0:
                _odi_feature_cap = 6
            else:
                _odi_feature_cap = self.config.ML_ABSOLUTE_MAX_FEATURES
            max_features = min(
                max(int(len(X) * self.config.ML_MAX_FEATURE_SAMPLE_RATIO), 3),
                _odi_feature_cap,
            )
            if X.shape[1] > max_features or X.shape[1] > 5:
                try:
                    keep_idx, selected_names = self._select_features_lasso(
                        X, beta_t_arr, feature_names, max_features
                    )
                    dropped = X.shape[1] - len(keep_idx)
                    X = X[:, keep_idx]
                    feature_names = selected_names
                    feature_cols = list(feature_names)
                    logger.info(
                        f"{mdro_key}: Lasso pruned {dropped} features → "
                        f"kept {len(feature_names)}: {feature_names}"
                    )
                except Exception as e:
                    logger.debug(
                        f"{mdro_key}: Lasso failed, keeping all: {e}"
                    )

            try:
                keep_corr_idx, pruned_names, dropped_corr = self._get_correlation_pruned_indices(
                    X, beta_t_arr, feature_names,
                    corr_threshold=self.config.ML_CORRELATION_PRUNE_THRESHOLD,
                )
                if dropped_corr:
                    X = X[:, keep_corr_idx]
                    feature_names = pruned_names
                    feature_cols = list(feature_names)
                    logger.info(
                        f"{mdro_key}: correlation-pruned {len(dropped_corr)} features → "
                        f"dropped {dropped_corr}"
                    )
            except Exception as e:
                logger.debug(f"{mdro_key}: correlation pruning failed: {e}")

            lasso_selected_features[mdro_key] = list(feature_names)

            try:
                corr_df = pd.DataFrame(
                    X, columns=feature_names
                ).corr()
                feature_correlation_matrices[mdro_key] = corr_df
            except Exception:
                pass

            eff_lr = (override.learning_rate
                      if override.learning_rate is not None else 0.05)
            eff_md = (override.max_depth
                      if override.max_depth is not None else 2)
            eff_ne = (override.n_estimators
                      if override.n_estimators is not None else 50)

            X_last = X[-1]
            try:
                q_preds, h1_model = self._train_multistep_hurdle_models(
                    X=X,
                    beta_t=beta_t_arr,
                    X_last=X_last,
                    forecast_periods=forecast_periods,
                    colonization_pressure=cp_arr_stat,
                    n_estimators=eff_ne,
                    max_depth=eff_md,
                    learning_rate=eff_lr,
                )
            except Exception as e:
                logger.warning(
                    f"{mdro_key}: multi-step hurdle failed: {e}"
                )
                continue

            _raw_cp_last = float(cp[-1]) if cp is not None else 1.0
            _cp_last_safe = max(_raw_cp_last, 1.0)

            q_case_fc: Dict[str, np.ndarray] = {}
            for q_key, beta_preds in q_preds.items():
                q_case_fc[q_key] = np.maximum(beta_preds * _cp_last_safe, 0.0)

            quantile_forecasts[mdro_key] = q_case_fc

            ml_fc = q_case_fc.get("q50", np.zeros(forecast_periods))
            ml_forecasts[mdro_key] = ml_fc

            try:
                full_beta_preds = np.maximum(h1_model.predict(X) if h1_model else beta_t_arr, 0.0)
                cp_lag_full = np.roll(np.maximum(cp_arr_stat, 1.0), 1)
                cp_lag_full[0] = max(cp_arr_stat[0], 1.0)
                full_nu = full_beta_preds * cp_lag_full

                y_lag1_full = np.roll(ic_arr, shift=1)
                y_lag1_full[0] = 0

                ee_model = MLEndemicEpidemicModel()
                ee_model.fit(full_nu, ic_arr, y_lag1_full)

                ee_fc = self.ee_forecast(ml_fc, ic_arr[-1], ee_model.lambda_, forecast_periods)
                ee_forecasts[mdro_key] = ee_fc
            except Exception as e:
                logger.debug(f"EE forecast failed: {e}")
                ee_forecasts[mdro_key] = ml_fc.copy()

            if h1_model is not None:
                inner_est = self._extract_estimator(h1_model)
                shap_fi = self.compute_shap_importance(inner_est, X, feature_names)
                if shap_fi is not None:
                    feature_importances[mdro_key] = shap_fi
                    shap_explanations[mdro_key] = (
                        self.generate_shap_explanation(
                            inner_est, X_last, feature_names, top_k=3
                        )
                    )
                elif hasattr(inner_est, "feature_importances_"):
                    fi_df = pd.DataFrame({
                        "feature": feature_names,
                        "importance": inner_est.feature_importances_,
                    }).sort_values("importance", ascending=False)
                    feature_importances[mdro_key] = fi_df
                    shap_explanations[mdro_key] = None
                elif hasattr(inner_est, "coef_"):
                    coefs = np.abs(inner_est.coef_).ravel()
                    fi_df = pd.DataFrame({
                        "feature": feature_names,
                        "importance": coefs,
                    }).sort_values("importance", ascending=False)
                    feature_importances[mdro_key] = fi_df
                    shap_explanations[mdro_key] = None
                else:
                    shap_explanations[mdro_key] = None
            else:
                shap_explanations[mdro_key] = None

            cv_mae, cv_rmse = np.nan, np.nan
            try:
                n_beta = len(beta_t_arr)
                if n_beta >= 12:
                    X_h1 = X[: n_beta - 1]
                    y_h1 = beta_t_arr[1: n_beta]
                    valid_h1 = (
                        np.all(np.isfinite(X_h1), axis=1)
                        & np.isfinite(y_h1)
                    )
                    X_h1 = X_h1[valid_h1]
                    y_h1 = y_h1[valid_h1]
                    if len(X_h1) >= 10:
                        cv_model = self._create_tweedie_estimator(
                            n_estimators=eff_ne,
                            max_depth=eff_md,
                            learning_rate=eff_lr,
                        )
                        n_splits = min(3, len(X_h1) // 5)
                        tscv = TimeSeriesSplit(n_splits=max(2, n_splits))
                        neg_mae = cross_val_score(
                            cv_model, X_h1, y_h1, cv=tscv,
                            scoring="neg_mean_absolute_error",
                        )
                        cv_mae = float(-np.mean(neg_mae))

                        neg_mse = cross_val_score(
                            cv_model, X_h1, y_h1, cv=tscv,
                            scoring="neg_mean_squared_error",
                        )
                        cv_rmse = float(np.sqrt(-np.mean(neg_mse)))
            except Exception:
                pass
            cv_scores_all[mdro_key] = {"mae": cv_mae, "rmse": cv_rmse}

            incident_aligned = feat_df["incident_cases"].values.astype(float)
            eff_z = (override.outbreak_z_score
                     if override.outbreak_z_score is not None
                     else self.config.OUTBREAK_Z_SCORE)
            eff_rw = (override.outbreak_rolling_window
                      if override.outbreak_rolling_window is not None
                      else self.config.OUTBREAK_ROLLING_WINDOW)
            eff_mf = (override.outbreak_min_floor
                      if override.outbreak_min_floor is not None
                      else self.config.OUTBREAK_MIN_FLOOR)

            self._wf_cache[mdro_key] = {
                "feat_df": feat_df,
                "feature_cols": list(original_feature_cols),
                "target_col": target_col,
                "incident_aligned": incident_aligned,
                "cp_aligned": feat_df["colonization_pressure"].values.astype(float),
                "eff_z": eff_z, "eff_rw": eff_rw, "eff_mf": eff_mf,
                "learning_rate": eff_lr, "max_depth": eff_md, "n_estimators": eff_ne,
            }

            try:
                cls_metrics = self._walk_forward_evaluate(
                    feat_df=feat_df,
                    feature_cols=original_feature_cols,
                    target_col=target_col,
                    incident_cases=incident_aligned,
                    outbreak_z_score=eff_z,
                    outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf,
                )
                classification_metrics_all[mdro_key] = cls_metrics
                if cls_metrics.is_valid:
                    logger.info(
                        f"{mdro_key}: ML only — "
                        f"AUROC={cls_metrics.auroc}, "
                        f"F1={cls_metrics.f1}, "
                        f"Sens={cls_metrics.sensitivity}, "
                        f"Spec={cls_metrics.specificity}"
                    )
            except Exception as e:
                logger.debug(f"{mdro_key}: ML only Walk-forward failed: {e}")
                classification_metrics_all[mdro_key] = (
                    ClassificationMetrics()
                )

            try:
                cp_aligned = feat_df["colonization_pressure"].values.astype(float)
                ee_eval = self._walk_forward_ee_evaluate(
                    feat_df=feat_df,
                    feature_cols=original_feature_cols,
                    target_col=target_col,
                    incident_cases=incident_aligned,
                    colonization_pressure=cp_aligned,
                    outbreak_z_score=eff_z,
                    outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf,
                    enable_ml_ensemble=True,
                )
                ee_evaluation_all[mdro_key] = ee_eval
                if ee_eval.is_valid:
                    _decision_str = (
                        f", Decision P(OB)={ee_eval.calibrated_threshold_ee:.3f}"
                        if ee_eval.calibrated_threshold_ee is not None else ""
                    )
                    logger.info(
                        f"{mdro_key}: SOLVAR Eval — "
                        f"RMSE={ee_eval.rmse:.3f}, "
                        f"MAE={ee_eval.mae:.3f}, "
                        f"EE AUROC={ee_eval.auroc_ee}, "
                        f"EE F1={ee_eval.f1_ee}, "
                        f"EE Sens={ee_eval.sensitivity_ee}, "
                        f"EE Spec={ee_eval.specificity_ee}"
                        f"{_decision_str}"
                    )
            except Exception as e:
                logger.debug(f"{mdro_key}: EE evaluation failed: {e}")
                ee_evaluation_all[mdro_key] = EEEvaluationMetrics()

            try:
                solvar_probs = self._compute_prospective_solvar_probabilities(
                    feat_df=feat_df, feature_cols=original_feature_cols,
                    target_col=target_col, incident_cases=incident_aligned,
                    colonization_pressure=feat_df["colonization_pressure"].values.astype(float),
                    horizon=3 if getattr(self.config, "INCLUDE_MULTIHORIZON", True) else 1,
                    outbreak_z_score=eff_z, outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf, learning_rate=eff_lr,
                    max_depth=eff_md, n_estimators=eff_ne,
                    ee_metrics=ee_evaluation_all.get(mdro_key),
                )
                if solvar_probs is not None:
                    _cls_pf = classification_metrics_all.get(mdro_key)
                    if _cls_pf is not None and getattr(_cls_pf, "calibrated_threshold", None) is not None:
                        solvar_probs["ml_decision_threshold"] = float(_cls_pf.calibrated_threshold)
                    solvar_prob_forecasts[mdro_key] = solvar_probs
            except Exception as e:
                logger.debug(f"{mdro_key}: prospective SOLVAR probabilities failed: {e}")

            try:
                feat_df_empty = feat_df.copy()
                feat_df_empty["dummy_const"] = 1.0
                _const_cp = np.full_like(
                    cp_aligned, max(float(np.mean(cp_aligned)), 1.0)
                )
                ee_standalone = self._walk_forward_ee_evaluate(
                    feat_df=feat_df_empty,
                    feature_cols=["dummy_const"],
                    target_col=target_col,
                    incident_cases=incident_aligned,
                    colonization_pressure=_const_cp,
                    outbreak_z_score=eff_z,
                    outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf,
                    enable_ml_ensemble=False,
                )
                standalone_ee_all[mdro_key] = ee_standalone
                if ee_standalone.is_valid:
                    logger.info(f"{mdro_key}: Standalone EE Baseline — AUROC={ee_standalone.auroc_ee}")
            except Exception as e:
                logger.debug(f"{mdro_key}: Standalone EE evaluation failed: {e}")
                standalone_ee_all[mdro_key] = EEEvaluationMetrics()

            try:
                naive_m = self._walk_forward_naive_evaluate(
                    incident_cases=incident_aligned,
                    outbreak_z_score=eff_z,
                    outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf,
                )
                naive_metrics_all[mdro_key] = naive_m
                if naive_m.is_valid:
                    logger.info(
                        f"{mdro_key}: Naive Baseline — "
                        f"AUROC={naive_m.auroc}, F1={naive_m.f1}, "
                        f"PPV={naive_m.ppv}, NPV={naive_m.npv}"
                    )
            except Exception as e:
                logger.debug(f"{mdro_key}: Naive evaluation failed: {e}")
                naive_m = ClassificationMetrics()
                naive_metrics_all[mdro_key] = naive_m

            try:
                arima_m = self._walk_forward_arima_evaluate(
                    incident_cases=incident_aligned,
                    outbreak_z_score=eff_z,
                    outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf,
                )
                arima_metrics_all[mdro_key] = arima_m
                if arima_m.is_valid:
                    logger.info(
                        f"{mdro_key}: ARIMA Baseline — "
                        f"AUROC={arima_m.auroc}, F1={arima_m.f1}"
                    )
            except Exception as e:
                logger.debug(f"{mdro_key}: ARIMA evaluation failed: {e}")
                arima_m = ClassificationMetrics()
                arima_metrics_all[mdro_key] = arima_m

            try:
                glm_m = self._walk_forward_glm_evaluate(
                    feat_df=feat_df,
                    feature_cols=original_feature_cols,
                    target_col=target_col,
                    incident_cases=incident_aligned,
                    outbreak_z_score=eff_z,
                    outbreak_rolling_window=eff_rw,
                    outbreak_min_floor=eff_mf,
                )
                glm_metrics_all[mdro_key] = glm_m
                if glm_m.is_valid:
                    logger.info(
                        f"{mdro_key}: GLM Baseline — "
                        f"AUROC={glm_m.auroc}, F1={glm_m.f1}"
                    )
            except Exception as e:
                logger.debug(f"{mdro_key}: GLM evaluation failed: {e}")
                glm_m = ClassificationMetrics()
                glm_metrics_all[mdro_key] = glm_m

        anomaly_scores = None
        anomaly_mask = None
        try:
            combined_cols: List[np.ndarray] = []
            min_len = min(
                (len(ts_) for ts_ in time_series.values()
                 if not isinstance(ts_, str)),
                default=0,
            )
            if min_len >= 10:
                for mk, ts_ in time_series.items():
                    if mk.startswith("_"):
                        continue
                    col_name = (
                        "incident_cases"
                        if "incident_cases" in ts_.columns
                        else "count"
                    )
                    vals = ts_[col_name].values[-min_len:].astype(float)
                    combined_cols.append(vals)
                if combined_cols:
                    X_anom = np.column_stack(combined_cols)
                    iso = IsolationForest(
                        contamination=self.config.ANOMALY_CONTAMINATION,
                        random_state=42,
                    )
                    preds = iso.fit_predict(X_anom)
                    anomaly_scores = iso.decision_function(X_anom)
                    anomaly_mask = preds == -1
        except Exception as e:
            logger.debug(f"Anomaly detection failed: {e}")

        return {
            "ml_forecasts": ml_forecasts,
            "ee_forecasts": ee_forecasts,
            "feature_importances": feature_importances,
            "cv_scores": cv_scores_all,
            "shap_explanations": shap_explanations,
            "classification_metrics": classification_metrics_all,
            "quantile_forecasts": quantile_forecasts,
            "lasso_selected_features": lasso_selected_features,
            "feature_correlation_matrix": feature_correlation_matrices,
            "beta_t_stats": beta_t_stats,
            "anomaly_scores": anomaly_scores,
            "anomaly_mask": anomaly_mask,
            "ee_evaluation": ee_evaluation_all,
            "solvar_prob_forecasts": solvar_prob_forecasts,
            "standalone_ee_metrics": standalone_ee_all,
            "naive_metrics": naive_metrics_all,
            "arima_metrics": arima_metrics_all,
            "glm_metrics": glm_metrics_all,
        }

class SensitivityAnalysisRunner:
    DEDUP_WINDOWS = [7, 14, 30]
    OUTBREAK_Z_SCORES = [1.0, 1.5, 2.0]
    DECAY_SETTINGS = [("20% (Fast Decay)", 0.20), ("35% (Baseline)", 0.35),
                       ("50% (Slow Decay)", 0.50), ("No Decay (Uniform)", None)]
    CORR_SETTINGS = [("Strict (0.40)", 0.40), ("Adaptive (Baseline)", None),
                      ("Loose (0.90)", 0.90)]
    EE_BOUND_SETTINGS = [("Narrow (0 to 1.0)", 1.0), ("Standard (0 to 3.0)", 3.0),
                          ("Wide (0 to 10.0)", 10.0)]

    def __init__(self, forecaster: "MDROForecaster"):
        self.forecaster = forecaster
        self.config = forecaster.config
        self.pipeline = forecaster.ml_pipeline

    @staticmethod
    def _metrics_row(y_true, y_score, thr: Optional[float] = None) -> Dict[str, Any]:
        row: Dict[str, Any] = {k: None for k in
                               ["auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi",
                                "sens", "sens_lo", "sens_hi", "spec", "spec_lo", "spec_hi"]}
        if not HAS_SKLEARN or y_true is None or y_score is None or len(np.unique(y_true)) < 2:
            return row
        try:
            row["auroc"] = float(roc_auc_score(y_true, y_score))
            row["auprc"] = float(average_precision_score(y_true, y_score))
            if thr is None:
                logger.debug(
                    "Sensitivity metrics: no train-only threshold supplied — "
                    "falling back to validation-set threshold selection (Sens/Spec only).")
                thr = SOLVARPipeline._select_train_only_threshold_with_recall_floor(
                    y_true, y_score, max_threshold=0.90)
            y_pred = (y_score >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
            row["sens"] = float(tp) / max(tp + fn, 1)
            row["spec"] = float(tn) / max(tn + fp, 1)

            rng = np.random.default_rng(42)
            n = len(y_true)
            boot_auroc, boot_auprc, boot_sens, boot_spec = [], [], [], []
            for _ in range(1000):
                idx = rng.choice(n, size=n, replace=True)
                yt, ys = y_true[idx], y_score[idx]
                if len(np.unique(yt)) < 2:
                    continue
                try:
                    boot_auroc.append(roc_auc_score(yt, ys))
                    boot_auprc.append(average_precision_score(yt, ys))
                    yp = (ys >= thr).astype(int)
                    tn_b, fp_b, fn_b, tp_b = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
                    boot_sens.append(tp_b / max(tp_b + fn_b, 1))
                    boot_spec.append(tn_b / max(tn_b + fp_b, 1))
                except Exception:
                    continue
            for key, arr in [("auroc", boot_auroc), ("auprc", boot_auprc),
                             ("sens", boot_sens), ("spec", boot_spec)]:
                if len(arr) >= 50:
                    row[f"{key}_lo"] = float(np.percentile(arr, 2.5))
                    row[f"{key}_hi"] = float(np.percentile(arr, 97.5))
        except Exception as e:
            logger.debug(f"Sensitivity metrics computation failed: {e}")
        return row

    def run_outbreak_threshold_sensitivity(self) -> Dict[str, Dict[str, Dict]]:
        results: Dict[str, Dict[str, Dict]] = {}
        for mdro_key, cache in self.pipeline._wf_cache.items():
            results[mdro_key] = {}
            for z in self.OUTBREAK_Z_SCORES:
                try:
                    ee_m = self.pipeline._walk_forward_ee_evaluate(
                        feat_df=cache["feat_df"], feature_cols=cache["feature_cols"],
                        target_col=cache["target_col"], incident_cases=cache["incident_aligned"],
                        colonization_pressure=cache["cp_aligned"], outbreak_z_score=z,
                        outbreak_rolling_window=cache["eff_rw"], outbreak_min_floor=cache["eff_mf"],
                        mdro_key=mdro_key, learning_rate=cache["learning_rate"],
                        max_depth=cache["max_depth"], n_estimators=cache["n_estimators"],
                        enable_ml_ensemble=True)
                    row = self._metrics_row(ee_m.val_outbreak_true, ee_m.val_outbreak_prob,
                                            thr=ee_m.calibrated_threshold_ee)
                    row["n_validation"] = ee_m.n_validation
                    row["n_outbreaks"] = ee_m.n_outbreaks
                except Exception as e:
                    logger.debug(f"Outbreak-threshold sensitivity failed ({mdro_key}, z={z}): {e}")
                    row = self._metrics_row(None, None)
                results[mdro_key][f"{z} Z-Score"] = row
        return results

    def run_decay_halflife_sensitivity(self) -> Dict[str, Dict[str, Dict]]:
        results: Dict[str, Dict[str, Dict]] = {}
        orig_ratio = getattr(self.config, "ML_DECAY_HALF_LIFE_RATIO", 0.35)
        for mdro_key, cache in self.pipeline._wf_cache.items():
            results[mdro_key] = {}
            for label, ratio in self.DECAY_SETTINGS:
                self.config.ML_DECAY_HALF_LIFE_RATIO = ratio if ratio is not None else 1e9
                try:
                    ee_m = self.pipeline._walk_forward_ee_evaluate(
                        feat_df=cache["feat_df"], feature_cols=cache["feature_cols"],
                        target_col=cache["target_col"], incident_cases=cache["incident_aligned"],
                        colonization_pressure=cache["cp_aligned"], outbreak_z_score=cache["eff_z"],
                        outbreak_rolling_window=cache["eff_rw"], outbreak_min_floor=cache["eff_mf"],
                        mdro_key=mdro_key, learning_rate=cache["learning_rate"],
                        max_depth=cache["max_depth"], n_estimators=cache["n_estimators"],
                        enable_ml_ensemble=True)
                    row = self._metrics_row(ee_m.val_outbreak_true, ee_m.val_outbreak_prob,
                                            thr=ee_m.calibrated_threshold_ee)
                    row["n_validation"] = ee_m.n_validation
                    row["n_outbreaks"] = ee_m.n_outbreaks
                except Exception as e:
                    logger.debug(f"Decay sensitivity failed ({mdro_key}, {label}): {e}")
                    row = self._metrics_row(None, None)
                results[mdro_key][label] = row
        self.config.ML_DECAY_HALF_LIFE_RATIO = orig_ratio
        return results

    def run_correlation_filter_sensitivity(self) -> Dict[str, Dict[str, Dict]]:
        results: Dict[str, Dict[str, Dict]] = {}
        had_override = hasattr(self.config, "SENSITIVITY_CORR_THR")
        orig_val = getattr(self.config, "SENSITIVITY_CORR_THR", None)
        for mdro_key, cache in self.pipeline._wf_cache.items():
            results[mdro_key] = {}
            for label, thr in self.CORR_SETTINGS:
                if thr is None:
                    if hasattr(self.config, "SENSITIVITY_CORR_THR"):
                        delattr(self.config, "SENSITIVITY_CORR_THR")
                else:
                    self.config.SENSITIVITY_CORR_THR = thr
                try:
                    ee_m = self.pipeline._walk_forward_ee_evaluate(
                        feat_df=cache["feat_df"], feature_cols=cache["feature_cols"],
                        target_col=cache["target_col"], incident_cases=cache["incident_aligned"],
                        colonization_pressure=cache["cp_aligned"], outbreak_z_score=cache["eff_z"],
                        outbreak_rolling_window=cache["eff_rw"], outbreak_min_floor=cache["eff_mf"],
                        mdro_key=mdro_key, learning_rate=cache["learning_rate"],
                        max_depth=cache["max_depth"], n_estimators=cache["n_estimators"],
                        enable_ml_ensemble=True)
                    row = self._metrics_row(ee_m.val_outbreak_true, ee_m.val_outbreak_prob,
                                            thr=ee_m.calibrated_threshold_ee)
                    row["n_validation"] = ee_m.n_validation
                    row["n_outbreaks"] = ee_m.n_outbreaks
                except Exception as e:
                    logger.debug(f"Correlation-filter sensitivity failed ({mdro_key}, {label}): {e}")
                    row = self._metrics_row(None, None)
                results[mdro_key][label] = row
        if had_override:
            self.config.SENSITIVITY_CORR_THR = orig_val
        elif hasattr(self.config, "SENSITIVITY_CORR_THR"):
            delattr(self.config, "SENSITIVITY_CORR_THR")
        return results

    def run_ee_bounds_sensitivity(self) -> Dict[str, Dict[str, Dict]]:
        results: Dict[str, Dict[str, Dict]] = {}
        orig_bound = getattr(self.config, "EE_LAMBDA_UPPER_BOUND", 3.0)
        for mdro_key, cache in self.pipeline._wf_cache.items():
            results[mdro_key] = {}
            for label, bound in self.EE_BOUND_SETTINGS:
                self.config.EE_LAMBDA_UPPER_BOUND = bound
                try:
                    ee_m = self.pipeline._walk_forward_ee_evaluate(
                        feat_df=cache["feat_df"], feature_cols=cache["feature_cols"],
                        target_col=cache["target_col"], incident_cases=cache["incident_aligned"],
                        colonization_pressure=cache["cp_aligned"], outbreak_z_score=cache["eff_z"],
                        outbreak_rolling_window=cache["eff_rw"], outbreak_min_floor=cache["eff_mf"],
                        mdro_key=mdro_key, learning_rate=cache["learning_rate"],
                        max_depth=cache["max_depth"], n_estimators=cache["n_estimators"],
                        enable_ml_ensemble=True)
                    row = self._metrics_row(ee_m.val_outbreak_true, ee_m.val_outbreak_prob,
                                            thr=ee_m.calibrated_threshold_ee)
                    row["n_validation"] = ee_m.n_validation
                    row["n_outbreaks"] = ee_m.n_outbreaks
                    row["mean_lambda"] = ee_m.lambda_used
                except Exception as e:
                    logger.debug(f"EE-bounds sensitivity failed ({mdro_key}, {label}): {e}")
                    row = self._metrics_row(None, None)
                results[mdro_key][label] = row
        self.config.EE_LAMBDA_UPPER_BOUND = orig_bound
        return results

    def run_dedup_window_sensitivity(self, df: pd.DataFrame, aggregation: str,
                                     lookback_days: int, ward_filter: Optional[str]) -> Dict[str, Dict[str, Dict]]:

        results: Dict[str, Dict[str, Dict]] = {}
        orig_dedup = self.config.DEDUP_WINDOW_DAYS
        orig_cp = self.config.CP_WINDOW_DAYS
        for window in self.DEDUP_WINDOWS:
            label = f"{window}-Day" + (" (Baseline)" if window == 7 else "")
            self.config.DEDUP_WINDOW_DAYS = window
            self.config.CP_WINDOW_DAYS = window
            try:
                tmp_forecaster = MDROForecaster(self.config)
                tmp_results = tmp_forecaster.run_pipeline(
                    df=df, aggregation=aggregation, lookback_days=lookback_days,
                    ward_filter=ward_filter, run_sensitivity=False)
                ind = tmp_results.get("indicators", {})
                for mdro_key in MDRO_REGISTRY:
                    results.setdefault(mdro_key, {})
                    ee_m = ind.get(mdro_key, {}).get("ee_evaluation")
                    if ee_m is not None and ee_m.is_valid:
                        row = self._metrics_row(ee_m.val_outbreak_true, ee_m.val_outbreak_prob,
                                                thr=ee_m.calibrated_threshold_ee)
                        row["n_validation"] = ee_m.n_validation
                        row["n_outbreaks"] = ee_m.n_outbreaks
                    else:
                        row = self._metrics_row(None, None)
                    results[mdro_key][label] = row
            except Exception as e:
                logger.error(f"Dedup-window sensitivity failed (window={window}): {e}")
                for mdro_key in MDRO_REGISTRY:
                    results.setdefault(mdro_key, {})[label] = self._metrics_row(None, None)
        self.config.DEDUP_WINDOW_DAYS = orig_dedup
        self.config.CP_WINDOW_DAYS = orig_cp
        return results

    def run_ensemble_ablation(self) -> Dict[str, Dict[str, Dict]]:
        results: Dict[str, Dict[str, Dict]] = {}
        for mdro_key in self.pipeline._wf_cache:
            ee_m = self.forecaster._indicators.get(mdro_key, {}).get("ee_evaluation")
            if ee_m is None or not getattr(ee_m, "is_valid", False):
                continue
            y_true = ee_m.val_outbreak_true
            variants = {
                "Direct ML expert (alone)": ee_m.val_prob_direct_ml_expert,
                "ML-informed EE expert (alone)": ee_m.val_prob_ml_informed_ee_expert,
                "Baseline EE expert (alone)": ee_m.val_prob_baseline_ee_expert,
                "Deterministic ML+EE composite": ee_m.val_prob_static_composite,
                "SOLVAR (online Hedge ensemble)": ee_m.val_outbreak_prob,
            }
            results[mdro_key] = {}
            for label, scores in variants.items():
                if scores is None or y_true is None or len(scores) != len(y_true):
                    row = self._metrics_row(None, None)
                else:
                    row = self._metrics_row(y_true, scores, thr=ee_m.calibrated_threshold_ee)
                    row["n_validation"] = len(y_true)
                    row["n_outbreaks"] = int(np.sum(y_true == 1))
                results[mdro_key][label] = row
        return results

    def run_all(self, df: Optional[pd.DataFrame] = None, aggregation: str = "weekly",
               lookback_days: int = 3650, ward_filter: Optional[str] = None) -> Dict[str, Any]:
        if not HAS_SKLEARN:
            return {}
        out: Dict[str, Any] = {}
        if getattr(self.config, "RUN_SENSITIVITY_OUTBREAK_THR", False):
            out["outbreak_threshold"] = self.run_outbreak_threshold_sensitivity()
        if getattr(self.config, "RUN_SENSITIVITY_DECAY", False):
            out["decay_halflife"] = self.run_decay_halflife_sensitivity()
        if getattr(self.config, "RUN_SENSITIVITY_CORR", False):
            out["correlation_filter"] = self.run_correlation_filter_sensitivity()
        if getattr(self.config, "RUN_SENSITIVITY_EE_BOUNDS", False):
            out["ee_bounds"] = self.run_ee_bounds_sensitivity()
        if getattr(self.config, "RUN_SENSITIVITY_ENSEMBLE_ABLATION", False):
            out["ensemble_ablation"] = self.run_ensemble_ablation()
        if getattr(self.config, "RUN_SENSITIVITY_DEDUP", False) and df is not None:
            out["dedup_window"] = self.run_dedup_window_sensitivity(
                df, aggregation, lookback_days, ward_filter)
        return out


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
        self._sensitivity_results: Optional[Dict[str, Any]] = None
        self.sensitivity_runner = SensitivityAnalysisRunner(self)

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
            parsed_dates = pd.to_datetime(df["RptReadyDate"], errors="coerce").dropna()
            if not parsed_dates.empty:
                self._max_data_date = parsed_dates.max().normalize()
                logger.info(f"Max RptReadyDate in database: {self._max_data_date.date()}")
            else:
                self._max_data_date = pd.Timestamp.now().normalize()
                logger.warning("RptReadyDate column found but no valid dates; falling back to now().")
        else:
            self._max_data_date = pd.Timestamp.now().normalize()
            logger.warning("RptReadyDate column not found; falling back to now().")

        logger.info(f"Identified {len(self._mdro_cases)} MDRO cases "
                    f"({self._mdro_cases['is_incident'].sum()} incident).")
        return len(self._mdro_cases)

    @staticmethod
    def _is_period_incomplete(period_end: pd.Timestamp, freq: str,
                              reference_date: Optional[pd.Timestamp] = None) -> bool:
        now = reference_date if reference_date is not None else pd.Timestamp.now().normalize()
        pe = pd.Timestamp(period_end).normalize()
        if freq.startswith("D"):
            return pe >= now
        elif freq.startswith("W"):
            return (pe - pd.Timedelta(days=6)) <= now <= pe
        elif freq.startswith("M"):
            nm = (pd.Timestamp(year=pe.year + 1, month=1, day=1)
                  if pe.month == 12
                  else pd.Timestamp(year=pe.year, month=pe.month + 1, day=1))
            return pe <= now < nm
        return False

    def aggregate(self, aggregation: str = "daily", lookback_days: Optional[int] = None,
                  ward_filter: Optional[str] = None):
        lookback = lookback_days or self.config.LOOKBACK_DAYS
        if self._mdro_cases is None or self._mdro_cases.empty:
            self._time_series = {}; self._incomplete_period_info = {}; self._colonization_data = {}
            return

        df = self._mdro_cases.copy()
        cutoff = self._max_data_date - timedelta(days=lookback)
        df = df[df["date"] >= cutoff]

        if ward_filter and ward_filter != "All":
            df = df[df["ward"] == ward_filter]

        freq_map = {"daily": "D", "weekly": "W-MON", "monthly": "MS"}
        freq = freq_map.get(aggregation, "W-MON")

        self._colonization_data = MDROCaseIdentifier.compute_colonization_pressure(
            df, freq=freq, window_days=int(getattr(self.config, "CP_WINDOW_DAYS", 7)),
            ward_filter=None, max_date=self._max_data_date)

        self._time_series = {}
        self._incomplete_period_info = {}

        for mdro_key in MDRO_REGISTRY:
            incidents = df[(df["mdro_type"] == mdro_key) & (df["is_incident"])]

            if incidents.empty:
                idx = pd.date_range(cutoff, self._max_data_date, freq=freq)
                ts = pd.DataFrame({"date": idx, "count": 0})
            else:
                ts = (incidents.set_index("date").resample(freq).size().reset_index(name="count"))
                range_end = max(pd.Timestamp(self._max_data_date),
                                pd.Timestamp(ts["date"].max()))
                full_idx = pd.date_range(ts["date"].min(), range_end, freq=freq)
                ts = (ts.set_index("date").reindex(full_idx, fill_value=0)
                      .reset_index().rename(columns={"index": "date"}))
            ts["date"] = pd.to_datetime(ts["date"])

            cp_df = self._colonization_data.get(mdro_key)
            if cp_df is not None and not cp_df.empty:
                cp_df["date"] = pd.to_datetime(cp_df["date"])
                ts = ts.merge(cp_df[["date", "incident_cases", "colonization_pressure", "exposed_wards", "mean_los"]],
                              on="date", how="left")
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
                if self._is_period_incomplete(last_date, freq,
                                              reference_date=self._max_data_date):
                    ip_count = int(ts["count"].iloc[-1])
                    now = self._max_data_date  # use dataset's max date, not wall-clock,
                    # so historical/offline runs annotate correctly
                    if freq.startswith("W"):
                        ps = last_date - pd.Timedelta(days=6)
                        de = max((now - ps).days, 0); td = 7
                    elif freq.startswith("M"):
                        ps = last_date
                        nm = (pd.Timestamp(year=ps.year + 1, month=1, day=1)
                              if ps.month == 12
                              else pd.Timestamp(year=ps.year, month=ps.month + 1, day=1))
                        de = max((now - ps).days, 0); td = (nm - ps).days
                    else:
                        de, td = 1, 1
                    prog = min(de / td, 1.0) if td > 0 else 0.0
                    self._incomplete_period_info[mdro_key] = {
                        "count": ip_count, "date": last_date,
                        "days_elapsed": de, "total_days": td, "progress": prog,
                    }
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
            self._indicators[mdro_key] = self.engine.compute_all_indicators(
                data, self.config, colonization_pressure=cp)
            if "exposed_wards" in ts.columns:
                self._indicators[mdro_key]["exposed_wards"] = ts["exposed_wards"].values.astype(float)

    def _run_ml_pipeline(self, is_facility_wide: bool = True):
        self._ml_results = None
        if not HAS_SKLEARN or not self.config.ML_ENABLED:
            return
        try:
            self._ml_results = self.ml_pipeline.run(
                time_series=self._time_series,
                indicators=self._indicators,
                forecast_periods=self.config.FORECAST_PERIODS,
                is_facility_wide=is_facility_wide,
            )
            for mdro_key in self._indicators:
                if mdro_key.startswith("_"):
                    continue
                ml_fc = self._ml_results.get("ml_forecasts", {}).get(mdro_key)
                ee_fc = self._ml_results.get("ee_forecasts", {}).get(mdro_key)
                feat_imp = self._ml_results.get("feature_importances", {}).get(mdro_key)
                cv = self._ml_results.get("cv_scores", {}).get(mdro_key, {})
                cls_m = self._ml_results.get("classification_metrics", {}).get(mdro_key)

                if ml_fc is not None:
                    self._indicators[mdro_key]["ml_forecast"] = ml_fc
                if ee_fc is not None:
                    self._indicators[mdro_key]["ee_forecast"] = ee_fc
                if feat_imp is not None:
                    self._indicators[mdro_key]["feature_importance"] = feat_imp
                if cv:
                    self._indicators[mdro_key]["ml_cv_scores"] = cv
                if cls_m is not None:
                    self._indicators[mdro_key]["classification_metrics"] = cls_m
                ee_e = self._ml_results.get("ee_evaluation", {}).get(mdro_key)
                if ee_e is not None:
                    self._indicators[mdro_key]["ee_evaluation"] = ee_e
                spf = self._ml_results.get("solvar_prob_forecasts", {}).get(mdro_key)
                if spf is not None:
                    self._indicators[mdro_key]["solvar_prob_forecast"] = spf

            if self._ml_results.get("anomaly_scores") is not None:
                self._indicators["_global_anomaly_scores"] = self._ml_results["anomaly_scores"]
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
            shap_text = shap_dict.get(mdro_key)

            prob_fc = prob_fc_dict.get(mdro_key) or ind.get("solvar_prob_forecast")
            if not prob_fc:
                continue

            p_solvar = list(prob_fc.get("p_solvar") or [])
            p_ml = list(prob_fc.get("p_ml") or [])
            exp_cases = list(prob_fc.get("expected_cases") or [])
            decision_thr = prob_fc.get("decision_threshold")
            ml_thr = prob_fc.get("ml_decision_threshold")
            ob_cases_thr = prob_fc.get("outbreak_threshold")

            if not p_solvar or decision_thr is None:
                continue
            thr = float(decision_thr)

            # ── t+1: ensembled SOLVAR outbreak probability ──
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

                msg = (f"Ensembled P(outbreak next period) = {p1:.2f} vs "
                       f"calibrated decision threshold {thr:.2f}")
                if ob_cases_thr is not None:
                    msg += f" (outbreak definition ≈ {ob_cases_thr:.0f} cases)"
                msg += "."
                if exp_cases:
                    msg += f" Expected cases ≈ {float(exp_cases[0]):.1f}."

                self._alerts.append(MDROAlert(
                    severity=severity, mdro_type=mdro_key,
                    title=f"{defn.display_name} — SOLVAR Outbreak Risk (Next Period)",
                    message=msg, value=p1,
                    shap_explanation=shap_text, is_predictive=True))

            # ── t+1: direct ML expert (secondary evidence) ──
            if p_ml and ml_thr is not None:
                p_ml1 = float(np.clip(p_ml[0], 0.0, 1.0))
                if p_ml1 >= float(ml_thr) and p1 < thr:
                    self._alerts.append(MDROAlert(
                        severity="medium", mdro_type=mdro_key,
                        title=f"{defn.display_name} — ML Expert Outbreak Risk (Next Period)",
                        message=(f"Direct ML expert P(outbreak) = {p_ml1:.2f} exceeds its "
                                 f"calibrated threshold {float(ml_thr):.2f}, although the "
                                 f"ensembled SOLVAR probability ({p1:.2f}) remains below "
                                 f"its threshold ({thr:.2f})."),
                        value=p_ml1, shap_explanation=shap_text, is_predictive=True))

            # ── t+2/t+3: early warning for resource pre-planning ──
            if (getattr(self.config, "INCLUDE_MULTIHORIZON", True)
                    and len(p_solvar) >= 2 and p1 < thr):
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

        severity_toggle_map = {
            "critical": self.config.ALERT_ENABLE_CRITICAL,
            "high": self.config.ALERT_ENABLE_HIGH,
            "medium": self.config.ALERT_ENABLE_MEDIUM,
            "info": self.config.ALERT_ENABLE_INFO,
        }
        self._alerts = [a for a in self._alerts if severity_toggle_map.get(a.severity, True)]

        if not self.config.ALERT_ENABLE_PREDICTIVE:
            self._alerts = [a for a in self._alerts if not a.is_predictive]

        self._alerts.sort(
            key=lambda a: {"critical": 0, "high": 1, "medium": 2, "info": 3}.get(a.severity, 9))
        return self._alerts

    def run_pipeline(self, df: pd.DataFrame, aggregation: str = "daily",
                     lookback_days: Optional[int] = None,
                     ward_filter: Optional[str] = None,
                     run_sensitivity: bool = True) -> Dict[str, Any]:
        self.config.DEFAULT_AGGREGATION = aggregation

        self.load_data(df)
        self.aggregate(aggregation, lookback_days, ward_filter)
        self.compute_indicators()

        is_facility_wide = (ward_filter is None or ward_filter == "All")
        self._run_ml_pipeline(is_facility_wide=is_facility_wide)

        alerts = self.generate_alerts()

        self._sensitivity_results = None
        if run_sensitivity and any([
            self.config.RUN_SENSITIVITY_DEDUP, self.config.RUN_SENSITIVITY_OUTBREAK_THR,
            self.config.RUN_SENSITIVITY_DECAY, self.config.RUN_SENSITIVITY_CORR,
            self.config.RUN_SENSITIVITY_EE_BOUNDS, self.config.RUN_SENSITIVITY_ENSEMBLE_ABLATION,
        ]):
            try:
                self._sensitivity_results = self.sensitivity_runner.run_all(
                    df=df, aggregation=aggregation,
                    lookback_days=lookback_days or self.config.LOOKBACK_DAYS,
                    ward_filter=ward_filter)
            except Exception as e:
                logger.error(f"Sensitivity analysis suite failed (non-fatal): {e}", exc_info=True)
                self._sensitivity_results = None

        summary: Dict[str, Dict] = {}
        for mdro_key, ts in self._time_series.items():
            data = ts["count"].values
            defn = MDRO_REGISTRY[mdro_key]
            ind = self._indicators.get(mdro_key, {})

            total = int(data.sum())
            cur = int(data[-1]) if len(data) > 0 else 0
            prev = int(data[-2]) if len(data) > 1 else 0
            chg = cur - prev
            chg_pct = (chg / prev * 100) if prev > 0 else 0.0
            ml_fc = ind.get("ml_forecast")
            ee_fc = ind.get("ee_forecast")
            nf_ml = float(ml_fc[0]) if ml_fc is not None and len(ml_fc) > 0 else None
            nf_ee = float(ee_fc[0]) if ee_fc is not None and len(ee_fc) > 0 else None
            cv = ind.get("ml_cv_scores", {})

            cls_m = ind.get("classification_metrics")
            cls_valid = cls_m.is_valid if cls_m else False
            ee_m = ind.get("ee_evaluation")

            summary[mdro_key] = {
                "display_name": defn.display_name,
                "full_name": defn.full_name,
                "total_cases": total,
                "current_period": cur,
                "previous_period": prev,
                "change": chg,
                "change_pct": chg_pct,
                "color": defn.color,
                "forecast_ml": nf_ml,
                "forecast_ee": nf_ee,
                "ml_cv_mae": cv.get("mae"),
                "ml_cv_rmse": cv.get("rmse"),
                "ml_available": ml_fc is not None,
                "cls_metrics_valid": cls_valid,
                "auroc": cls_m.auroc if cls_valid else None,
                "auprc": cls_m.auprc if cls_valid else None,
                "sensitivity": cls_m.sensitivity if cls_valid else None,
                "specificity": cls_m.specificity if cls_valid else None,
                "f1_score": cls_m.f1 if cls_valid else None,
                "ppv": cls_m.ppv if cls_valid else None,
                "npv": cls_m.npv if cls_valid else None,
                "ee_valid": ee_m.is_valid if ee_m else False,
                "ee_rmse": ee_m.rmse if (ee_m and ee_m.is_valid) else None,
                "ee_mae": ee_m.mae if (ee_m and ee_m.is_valid) else None,
                "ee_auroc": ee_m.auroc_ee if (ee_m and ee_m.is_valid) else None,
                "ee_auprc": ee_m.auprc_ee if (ee_m and ee_m.is_valid) else None,
                "ee_f1": ee_m.f1_ee if (ee_m and ee_m.is_valid) else None,
                "ee_sensitivity": ee_m.sensitivity_ee if (ee_m and ee_m.is_valid) else None,
                "ee_specificity": ee_m.specificity_ee if (ee_m and ee_m.is_valid) else None,
                "ee_lambda": ee_m.lambda_used if (ee_m and ee_m.is_valid) else None,
                "ee_ppv": ee_m.ppv_ee if (ee_m and ee_m.is_valid) else None,
                "ee_npv": ee_m.npv_ee if (ee_m and ee_m.is_valid) else None,
            }

        return {
            "summary": summary,
            "alerts": alerts,
            "time_series": self._time_series,
            "indicators": self._indicators,
            "incomplete_period_info": self._incomplete_period_info,
            "ml_results": self._ml_results,
            "max_data_date": self._max_data_date,
            "sensitivity_results": self._sensitivity_results,
        }

    @property
    def mdro_cases(self) -> Optional[pd.DataFrame]:
        return self._mdro_cases

class MDROChartRenderer:
    def __init__(self, config: DashboardConfig):
        self.config = config

    def _style_ax(self, ax: plt.Axes, title: str = "", integer_y: bool = True):
        ax.set_facecolor(self.config.BG_SECONDARY)
        ax.tick_params(colors=self.config.TEXT_SECONDARY, labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(self.config.GRID_COLOR)
        ax.spines["bottom"].set_color(self.config.GRID_COLOR)
        ax.grid(True, linestyle="--", alpha=0.15, color=self.config.GRID_COLOR)
        if title:
            ax.set_title(title, color=self.config.TEXT_PRIMARY, fontsize=11,
                         fontweight="bold", pad=10, loc="left")
        if integer_y:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))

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
        ext = agg_dates.append(pd.DatetimeIndex([ip_date]))
        return ext, ip_date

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
            ext_dates = agg_dates; ext_raw = raw; ip_date = None

        ax.fill_between(ext_dates, 0, ext_raw, color=color, alpha=0.15, zorder=2)
        ax.plot(ext_dates, ext_raw, color=color, linewidth=1.5, alpha=0.9, zorder=3, label="Incidence")

        if has_ip and ip_date is not None:
            ax.plot([agg_dates[-1], ip_date], [raw[-1], ip_count],
                    color=color, linewidth=1.8, alpha=0.7, linestyle="--", zorder=4)
            ax.scatter([ip_date], [ip_count], color=color, s=60, zorder=10,
                       edgecolors="white", linewidths=1.5)
            days_e = ip.get("days_elapsed", 0); days_t = ip.get("total_days", 7)
            ax.annotate(f"{int(ip_count)} ({days_e}/{days_t}d)", xy=(ip_date, ip_count),
                        xytext=(6, 8), textcoords="offset points", fontsize=7,
                        color=self.config.TEXT_PRIMARY, fontweight="bold", zorder=11,
                        bbox=dict(facecolor=self.config.BG_CARD, alpha=0.85, edgecolor=color,
                                  boxstyle="round,pad=0.25", linewidth=0.6))

        bb_up = indicators.get("bb_upper"); bb_low = indicators.get("bb_lower")
        if bb_up is not None:
            ax.fill_between(agg_dates, bb_low, bb_up, color=color, alpha=0.06, zorder=1, label="Bollinger Band")
            ax.plot(agg_dates, bb_up, color=color, linewidth=0.5, alpha=0.3, linestyle="--", zorder=2)
            ax.plot(agg_dates, bb_low, color=color, linewidth=0.5, alpha=0.3, linestyle="--", zorder=2)

        sma_s = indicators.get("sma_short"); sma_l = indicators.get("sma_long")
        if sma_s is not None:
            ax.plot(agg_dates, sma_s, color="#38bdf8", linewidth=1.2, alpha=0.8,
                    label=f"SMA-{self.config.SMA_SHORT}", zorder=4)
        if sma_l is not None:
            ax.plot(agg_dates, sma_l, color="#fbbf24", linewidth=1.2, alpha=0.8,
                    label=f"SMA-{self.config.SMA_LONG}", zorder=4)

        ml_fc = indicators.get("ml_forecast")
        ee_fc = indicators.get("ee_forecast")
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

            bridge_date = ip_date if ip_date is not None else agg_dates[-1]
            bridge_val = ip_count if has_ip else float(raw[-1])

            if ml_fc is not None and len(ml_fc) > 0:
                ml_n = min(len(ml_fc), len(fc_dates))
                ml_ext = np.concatenate([[bridge_val], ml_fc[:ml_n]])
                d_ml = pd.DatetimeIndex([bridge_date]).append(fc_dates[:ml_n])
                ax.plot(d_ml, ml_ext, color="#a78bfa", linewidth=1.5, alpha=0.7, linestyle="--",
                        zorder=7, label="ML Only Forecast")

            if ee_fc is not None and len(ee_fc) > 0:
                ee_n = min(len(ee_fc), len(fc_dates))
                ee_ext = np.concatenate([[bridge_val], ee_fc[:ee_n]])
                d_ee = pd.DatetimeIndex([bridge_date]).append(fc_dates[:ee_n])
                ax.plot(d_ee, ee_ext, color="#22d3ee", linewidth=2.5, alpha=0.95, linestyle="-",
                        zorder=8, label="SOLVAR Forecast")

            trans = blended_transform_factory(ax.transData, ax.transAxes)
            if has_ip and ip_date is not None:
                ax.axvline(x=ip_date, color=self.config.TEXT_MUTED, linewidth=0.8, linestyle=":", alpha=0.4)
                ax.text(ip_date, 0.97, " NOW", transform=trans, color=self.config.TEXT_MUTED,
                        fontsize=6, fontstyle="italic", va="top", ha="left")
                ax.text(fc_dates[0], 0.97, "FORECAST →", transform=trans, color=self.config.TEXT_MUTED,
                        fontsize=7, fontstyle="italic", va="top")
            else:
                fc_sep = fc_dates[0] - pd.Timedelta(days=2)
                ax.axvline(x=fc_sep, color=self.config.TEXT_MUTED, linewidth=1, linestyle=":", alpha=0.5)
                ax.text(fc_dates[0], 0.95, "FORECAST →", transform=trans, color=self.config.TEXT_MUTED,
                        fontsize=7, fontstyle="italic", va="top")

        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, loc="upper left", facecolor=self.config.BG_CARD,
                  edgecolor=self.config.GRID_COLOR, labelcolor=self.config.TEXT_SECONDARY, ncol=2)

        ml_tag = ""
        if ee_fc is not None:
            ml_tag = "  ⚡ SOLVAR"
        self._style_ax(ax, f"{defn.display_name} — Incidence Trend & Forecast{ml_tag}")

        all_dates = ext_dates
        if n_fc > 0:
            all_dates = ext_dates.append(fc_dates)
        n_all = len(all_dates)
        tick_step = max(1, n_all // 12)
        tick_positions = [all_dates[i] for i in range(0, n_all, tick_step)]
        tick_labels = [pd.Timestamp(d).strftime("%d/%m") for d in tick_positions]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)

    def render_ward_heatmap(self, ax, mdro_cases, mdro_key,
                            aggregation="daily", max_data_date=None):
        defn = MDRO_REGISTRY.get(mdro_key)
        if defn is None:
            return

        df = mdro_cases[mdro_cases["mdro_type"] == mdro_key].copy()

        if df.empty:
            ax.text(0.5, 0.5, f"No {defn.display_name} data for heatmap",
                    color=self.config.TEXT_MUTED, ha="center", va="center", fontsize=12, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")
            return

        reference_date = pd.Timestamp(max_data_date if max_data_date is not None else df["date"].max())
        cutoff_date = reference_date - pd.DateOffset(months=3)
        df = df[df["date"] >= cutoff_date]

        if df.empty:
            ax.text(0.5, 0.5, f"No {defn.display_name} cases in the past 3 months",
                    color=self.config.TEXT_MUTED, ha="center", va="center", fontsize=12, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")
            return

        period_code = {"daily": "D", "weekly": "W", "monthly": "M"}.get(aggregation, "W")
        df["period"] = df["date"].dt.to_period(period_code)
        pivot = df.groupby(["ward", "period"]).size().unstack(fill_value=0)

        if pivot.empty:
            self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")
            return

        ward_totals = pivot.sum(axis=1).sort_values(ascending=False)
        top_wards = ward_totals.head(12).index
        pivot = pivot.loc[pivot.index.isin(top_wards)]
        pivot = pivot.loc[ward_totals.loc[top_wards].index]

        cmap = LinearSegmentedColormap.from_list("mdro_cmap",
                                                 [self.config.BG_SECONDARY, defn.color_dark, defn.color, defn.glow])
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
                    ax.text(j, i, str(int(val)), ha="center", va="center", fontsize=6, color="white",
                            fontweight="bold")

        self._style_ax(ax, f"{defn.display_name} — Ward Incidence Heatmap (Past 3 Months)")

    def render_feature_importance_panel(self, ax, indicators, mdro_key):
        defn = MDRO_REGISTRY.get(mdro_key)
        if not defn:
            self._style_ax(ax, "Feature Importance");
            return
        feat_imp = indicators.get("feature_importance")
        if feat_imp is None or feat_imp.empty:
            ax.text(0.5, 0.5, "ML model not trained\n(need ≥20 data points)",
                    color=self.config.TEXT_MUTED, ha="center", va="center", fontsize=10, transform=ax.transAxes)
            self._style_ax(ax, f"{defn.display_name} — ML Feature Importance");
            return

        top = feat_imp.head(8).iloc[::-1]
        y_pos = np.arange(len(top))
        display_names = [str(fname).strip() for fname in top["feature"]]

        bar_colors = []
        for fname in display_names:
            if fname.startswith("cross_"):
                bar_colors.append("#a78bfa")
            elif fname.startswith("lag_"):
                bar_colors.append("#38bdf8")
            elif fname.startswith("roll_"):
                bar_colors.append("#22c55e")
            elif fname.startswith("diff_") or fname in ["cp_change", "ratio_short_long"]:
                bar_colors.append("#f59e0b")
            elif fname.endswith("_sin") or fname.endswith("_cos"):
                bar_colors.append("#ec4899")
            else:
                bar_colors.append("#94a3b8")

        ax.barh(y_pos, top["importance"].values, color=bar_colors, alpha=0.8, height=0.6, zorder=3,
                tick_label=display_names)
        ax.tick_params(axis='y', labelsize=7, colors=self.config.TEXT_SECONDARY)
        ax.set_xlabel("Mean |SHAP| value", fontsize=8, color=self.config.TEXT_SECONDARY)

        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#38bdf8", alpha=0.8, label="Autoregressive"),
            Patch(facecolor="#ec4899", alpha=0.8, label="Calendar harmonic"),
            Patch(facecolor="#f59e0b", alpha=0.8, label="Momentum"),
            Patch(facecolor="#22c55e", alpha=0.8, label="Rolling stat"),
        ]
        ax.legend(handles=legend_elements, fontsize=7, loc="lower right",
                  facecolor=self.config.BG_CARD, edgecolor=self.config.GRID_COLOR,
                  labelcolor=self.config.TEXT_SECONDARY)
        self._style_ax(ax, f"{defn.display_name} — ML Feature Importance (SHAP)", integer_y=False)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(display_names, fontsize=7, color=self.config.TEXT_SECONDARY)

    def render_full_dashboard(self, mdro_key, dates, indicators,
                              mdro_cases=None, aggregation="daily",
                              incomplete_period_info=None):

        axes_map: Dict[str, plt.Axes] = {}

        fig = plt.figure(figsize=(16, 12), dpi=100)
        fig.patch.set_facecolor(self.config.BG_PRIMARY)
        gs = gridspec.GridSpec(2, 2, figure=fig,
                              height_ratios=[2.2, 1],
                              hspace=0.35, wspace=0.25,
                              left=0.06, right=0.98, top=0.95, bottom=0.06)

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

    def render_overview_dashboard(self, all_time_series, all_indicators,
                                  incomplete_period_info=None):
        ip_all = incomplete_period_info or {}
        n = len(MDRO_REGISTRY)
        fig, axes = plt.subplots(n, 1, figsize=(14, 2.5 * n), dpi=100, gridspec_kw={"hspace": 0.5})
        fig.patch.set_facecolor(self.config.BG_PRIMARY)
        if n == 1:
            axes = [axes]
        axes_map: Dict[str, plt.Axes] = {}
        for i, (mdro_key, defn) in enumerate(MDRO_REGISTRY.items()):
            ax = axes[i]; axes_map[f"overview_{mdro_key}"] = ax
            ts = all_time_series.get(mdro_key)
            ind = all_indicators.get(mdro_key, {})
            ip = ip_all.get(mdro_key, {})
            if ts is None or ts.empty:
                self._style_ax(ax, f"{defn.display_name} — No Data"); continue
            dates = ts["date"].values
            raw = ind.get("raw", ts["count"].values.astype(float))
            x = np.arange(len(raw))

            has_ip = ip.get("count") is not None
            if has_ip:
                ip_count = float(ip["count"])
                ext_x = np.append(x, len(x)); ext_raw = np.append(raw, ip_count)
            else:
                ext_x = x; ext_raw = raw

            ax.fill_between(ext_x, 0, ext_raw, color=defn.color, alpha=0.15, zorder=2)
            ax.plot(ext_x, ext_raw, color=defn.color, linewidth=1.2, alpha=0.8, zorder=3)

            if has_ip:
                ax.plot([x[-1], len(x)], [raw[-1], ip_count], color=defn.color, linewidth=1.5,
                        alpha=0.6, linestyle="--", zorder=4)
                ax.scatter([len(x)], [ip_count], color=defn.color, s=30, zorder=10,
                           edgecolors="white", linewidths=1)

            ema = ind.get("ema")
            if ema is not None:
                ax.plot(x, ema, color="#38bdf8", linewidth=1, alpha=0.6, zorder=4)

            fc_start = len(ext_x)
            ee_fc = ind.get("ee_forecast")
            ml_fc = ind.get("ml_forecast")

            if ml_fc is not None and len(ml_fc) > 0:
                ml_x = np.arange(fc_start, fc_start + len(ml_fc))
                bridge_x = fc_start - 1;
                bridge_val = ext_raw[-1] if len(ext_raw) > 0 else 0
                ax.plot([bridge_x, ml_x[0]], [bridge_val, ml_fc[0]], color="#a78bfa",
                        linewidth=1.5, alpha=0.7, linestyle="--", zorder=5)
                ax.plot(ml_x, ml_fc, color="#a78bfa", linewidth=1.5, alpha=0.7, linestyle="--", zorder=5)

            if ee_fc is not None and len(ee_fc) > 0:
                ee_x = np.arange(fc_start, fc_start + len(ee_fc))
                bridge_x = fc_start - 1;
                bridge_val = ext_raw[-1] if len(ext_raw) > 0 else 0
                ax.plot([bridge_x, ee_x[0]], [bridge_val, ee_fc[0]], color="#22d3ee",
                        linewidth=2, alpha=0.7, linestyle="-", zorder=6)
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
            ax.set_xticks(positions);
            ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)

            total = int(np.sum(raw))
            if has_ip:
                total += int(ip["count"])
            ax.text(0.99, 0.92, f"Total: {total}", transform=ax.transAxes, fontsize=9,
                    fontweight="bold", color=self.config.TEXT_SECONDARY, ha="right", va="top",
                    bbox=dict(facecolor=self.config.BG_CARD, edgecolor=self.config.GRID_COLOR, alpha=0.8,
                              boxstyle="round,pad=0.3"))

            ml_badge = ""
            if ee_fc is not None or ml_fc is not None:
                ml_badge = "⚡ SOLVAR"
            if ml_badge:
                ax.text(0.99, 0.40, ml_badge, transform=ax.transAxes, fontsize=8,
                        fontweight="bold", color="#a78bfa", ha="right", va="top",
                        bbox=dict(facecolor=self.config.BG_CARD, edgecolor="#a78bfa",
                                  alpha=0.8, boxstyle="round,pad=0.2"))

            cls_m = ind.get("classification_metrics")
            if cls_m and cls_m.is_valid and cls_m.auroc is not None:
                auroc_color = (self.config.POSITIVE_COLOR if cls_m.auroc >= 0.80
                               else "#f59e0b" if cls_m.auroc >= 0.60
                               else self.config.NEGATIVE_COLOR)
                ax.text(0.99, 0.18, f"AUC:{cls_m.auroc:.2f}", transform=ax.transAxes,
                        fontsize=7, fontweight="bold", color=auroc_color, ha="right", va="top",
                        bbox=dict(facecolor=self.config.BG_CARD, edgecolor=auroc_color,
                                  alpha=0.8, boxstyle="round,pad=0.15"))

            self._style_ax(ax, f"{defn.icon_char}  {defn.display_name}  —  {defn.full_name}")
        return fig, axes_map

class OrganismSidebarCard(ctk.CTkFrame):
    _CANVAS_BG = "#111538"

    def __init__(self, parent, mdro_key, defn, command, **kwargs):
        super().__init__(parent, fg_color="#111538", corner_radius=6,
                         border_width=1, border_color="#1a1e42", **kwargs)
        self.mdro_key = mdro_key; self.defn = defn; self.command = command
        self._selected = False; self._sparkline_data = None
        self._count_text = "--"; self._change_text = ""; self._change_color = "#94a3b8"
        self._redraw_after_id = None

        self.grid_rowconfigure(0, weight=1); self.grid_columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, bg=self._CANVAS_BG, highlightthickness=0, bd=0, height=150)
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
        self.configure(border_color=self.defn.color if selected else "#1a1e42",
                       border_width=2 if selected else 1)
        self._full_redraw()

    def update_stats(self, current, change, change_pct):
        self._count_text = str(current)
        if change > 0:
            arrow, self._change_color = "▲", "#ef4444"
        elif change < 0:
            arrow, self._change_color = "▼", "#22c55e"
        else:
            arrow, self._change_color = "—", "#94a3b8"
        self._change_text = f"{arrow} {abs(change)} ({abs(change_pct):.0f}%)"
        self._full_redraw()

    def update_sparkline(self, data):
        self._sparkline_data = data.copy() if data is not None else None
        self._full_redraw()

    def _full_redraw(self):
        self.canvas.delete("all")
        w = self.canvas.winfo_width(); h = self.canvas.winfo_height()
        if w <= 1 or h <= 1:
            return

        data = self._sparkline_data
        if data is not None and len(data) >= 2:
            pad_top = 22; pad_bot = 18; plot_h = h - pad_top - pad_bot
            if plot_h >= 4:
                min_val = float(np.min(data)); max_val = float(np.max(data))
                val_range = max_val - min_val
                if val_range < 0.5:
                    val_range = max(max_val, 1.0); min_val = 0.0
                n = len(data); step = w / max(n - 1, 1)
                coords = []
                for i in range(n):
                    x = i * step
                    norm = (data[i] - min_val) / val_range
                    y = h - pad_bot - (norm * plot_h)
                    coords.append((x, y))

                fill_pts = [coords[0][0], h]
                for x, y in coords:
                    fill_pts.extend([x, y])
                fill_pts.extend([coords[-1][0], h])
                self.canvas.create_polygon(fill_pts, fill=self.defn.color_dark, outline="")

                line_pts = []
                for x, y in coords:
                    line_pts.extend([x, y])
                if len(line_pts) >= 4:
                    self.canvas.create_line(line_pts, fill=self.defn.color, width=1.5, smooth=True)

                lx, ly = coords[-1]; r = 2.5
                self.canvas.create_oval(lx - r, ly - r, lx + r, ly + r,
                                        fill=self.defn.color, outline="white", width=1)

        pad_x = 8
        self.canvas.create_text(pad_x, 7, text=f"{self.defn.icon_char} {self.defn.display_name}",
                                anchor="nw", fill=self.defn.color, font=("Segoe UI", 11, "bold"))
        self.canvas.create_text(w - pad_x, 7, text=self._count_text,
                                anchor="ne", fill="#e2e8f0", font=("Segoe UI", 13, "bold"))
        self.canvas.create_text(w - pad_x, h - 7, text=self._change_text,
                                anchor="se", fill=self._change_color, font=("Segoe UI", 9))


class CollapsibleAlertsPanel(ctk.CTkFrame):
    def __init__(self, parent, title="ALERTS", **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        self.is_expanded = False; self.alert_count = 0; self.alerts_data = []
        self.header_frame = ctk.CTkFrame(self, fg_color="#111538", corner_radius=6,
                                         border_width=1, border_color="#1a1e42")
        self.header_frame.pack(fill="x", ipady=2)
        self.title_label = ctk.CTkLabel(self.header_frame, text=f"▼ {title}",
                                        font=ctk.CTkFont(size=11, weight="bold"), text_color="#94a3b8")
        self.title_label.pack(side="left", padx=10, pady=5)
        self.badge_canvas = tk.Canvas(self.header_frame, width=22, height=22,
                                      bg="#111538", highlightthickness=0)
        self.badge_canvas.pack(side="right", padx=10)
        self.header_frame.bind("<Button-1>", self.toggle)
        self.title_label.bind("<Button-1>", self.toggle)
        self.badge_canvas.bind("<Button-1>", self.toggle)
        self.content_frame = ctk.CTkScrollableFrame(self, fg_color="transparent", height=0)

    def toggle(self, event=None):
        if self.is_expanded:
            self.content_frame.pack_forget()
            self.title_label.configure(text="▼ ALERTS")
            self.header_frame.configure(fg_color="#111538", border_color="#1a1e42")
        else:
            self.content_frame.pack(fill="x", expand=True, pady=(5, 0))
            self.content_frame.configure(height=200)
            self.title_label.configure(text="▲ ALERTS")
            self.header_frame.configure(fg_color="#1e293b", border_color="#334155")
        self.is_expanded = not self.is_expanded

    def update_alerts(self, alerts):
        self.alerts_data = alerts; self.alert_count = len(alerts)
        self.badge_canvas.delete("all")
        if self.alert_count > 0:
            self.badge_canvas.create_oval(2, 2, 20, 20, fill="#ef4444", outline="")
            txt = str(self.alert_count) if self.alert_count < 99 else "99+"
            self.badge_canvas.create_text(11, 11, text=txt, fill="white", font=("Arial", 9, "bold"))
        for widget in self.content_frame.winfo_children():
            widget.destroy()
        if not alerts:
            ctk.CTkLabel(self.content_frame, text="No active alerts",
                         text_color="#475569", font=ctk.CTkFont(size=10)).pack(pady=10)
            return
        severity_colors = {"critical": "#ef4444", "high": "#f59e0b", "medium": "#3b82f6", "info": "#64748b"}
        severity_icons = {"critical": "🔴", "high": "🟠", "medium": "🔵", "info": "⚪"}
        for alert in alerts:
            color = severity_colors.get(alert.severity, "#64748b")
            icon = severity_icons.get(alert.severity, "⚪")
            card = ctk.CTkFrame(self.content_frame, fg_color="#0f1129", corner_radius=4,
                                border_width=1, border_color=color)
            card.pack(fill="x", padx=2, pady=3)
            title_text = f"{icon} {alert.title}"
            ctk.CTkLabel(card, text=title_text, font=ctk.CTkFont(size=10, weight="bold"),
                         text_color=color, anchor="w").pack(fill="x", padx=6, pady=(4, 0))
            ctk.CTkLabel(card, text=alert.message, font=ctk.CTkFont(size=9), text_color="#94a3b8",
                         wraplength=220, justify="left", anchor="w").pack(fill="x", padx=6, pady=(0, 2))
            if alert.shap_explanation:
                ctk.CTkLabel(card, text=f"🔍 {alert.shap_explanation}", font=ctk.CTkFont(size=8),
                             text_color="#a78bfa", wraplength=220, justify="left",
                             anchor="w").pack(fill="x", padx=6, pady=(0, 4))

class CollapsiblePerformancePanel(ctk.CTkFrame):

    def __init__(self, parent, title="MODEL PERFORMANCE", **kwargs):
        super().__init__(parent, fg_color="transparent", **kwargs)
        self.is_expanded = False

        self.header_frame = ctk.CTkFrame(self, fg_color="#111538", corner_radius=6,
                                         border_width=1, border_color="#1a1e42")
        self.header_frame.pack(fill="x", ipady=2)

        self.title_label = ctk.CTkLabel(
            self.header_frame, text=f"▼ 📋 {title}",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#94a3b8")
        self.title_label.pack(side="left", padx=10, pady=5)

        self.status_badge = ctk.CTkLabel(
            self.header_frame, text="", font=ctk.CTkFont(size=9, weight="bold"),
            text_color="#475569")
        self.status_badge.pack(side="right", padx=10)

        self.header_frame.bind("<Button-1>", self.toggle)
        self.title_label.bind("<Button-1>", self.toggle)
        self.status_badge.bind("<Button-1>", self.toggle)

        self.content_frame = ctk.CTkScrollableFrame(self, fg_color="transparent", height=0)
        self._metrics_label = ctk.CTkLabel(
            self.content_frame, text="Select organism & refresh",
            font=ctk.CTkFont(size=9), text_color="#475569",
            justify="left", anchor="w")
        self._metrics_label.pack(padx=8, pady=(2, 5), fill="x")

    def toggle(self, event=None):
        if self.is_expanded:
            self.content_frame.pack_forget()
            self.title_label.configure(text="▼ MODEL PERFORMANCE")
            self.header_frame.configure(fg_color="#111538", border_color="#1a1e42")
        else:
            self.content_frame.pack(fill="x", expand=True, pady=(5, 0))
            self.content_frame.configure(height=220)
            self.title_label.configure(text="▲ MODEL PERFORMANCE")
            self.header_frame.configure(fg_color="#1e293b", border_color="#334155")
        self.is_expanded = not self.is_expanded

    def update_metrics(self, text: str, text_color: str = "#94a3b8",
                       badge_text: str = "", badge_color: str = "#475569"):
        self._metrics_label.configure(text=text, text_color=text_color)
        self.status_badge.configure(text=badge_text, text_color=badge_color)

class MDROSettingsDialog(ctk.CTkToplevel):
    def __init__(self, parent, config: DashboardConfig, on_save_callback=None):
        super().__init__(parent)
        self.title("⚙ MDRO-Specific ML Settings")
        self.geometry("440x720")
        self.resizable(False, False)
        try:
            self.attributes("-topmost", True)
        except Exception:
            pass

        self.config = config
        self.on_save_callback = on_save_callback
        self._mdro_keys_list: List[str] = list(MDRO_REGISTRY.keys())
        self._current_mdro: str = self._mdro_keys_list[0]
        self._entries: Dict[str, ctk.CTkEntry] = {}

        self._build_ui()
        self._load_values(self._current_mdro)

    def _build_ui(self):
        self.configure(fg_color="#0f1129")

        sel_frame = ctk.CTkFrame(self, fg_color="transparent")
        sel_frame.pack(fill="x", padx=20, pady=(15, 5))
        ctk.CTkLabel(sel_frame, text="Organism:",
                     font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#94a3b8").pack(side="left", padx=(0, 10))

        display_names = [f"{MDRO_REGISTRY[k].display_name} ({k})"
                         for k in self._mdro_keys_list]
        self._mdro_var = ctk.StringVar(value=display_names[0])
        self._mdro_combo = ctk.CTkComboBox(
            sel_frame, variable=self._mdro_var, values=display_names,
            width=260, height=28, font=ctk.CTkFont(size=11),
            fg_color="#111538", border_color="#1a1e42", button_color="#1e40af",
            command=self._on_mdro_selected,
        )
        self._mdro_combo.pack(side="left", fill="x", expand=True)

        ctk.CTkFrame(self, height=2, fg_color="#1a1e42").pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(self, text="── ML Model Parameters ──",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#64748b").pack(padx=20, anchor="w")

        ml_frame = ctk.CTkFrame(self, fg_color="transparent")
        ml_frame.pack(fill="x", padx=20, pady=5)
        ml_frame.grid_columnconfigure(1, weight=1)

        self._add_param_row(ml_frame, "learning_rate", "Learning Rate", 0)
        self._add_param_row(ml_frame, "max_depth", "Max Depth", 1)
        self._add_param_row(ml_frame, "n_estimators", "N Estimators", 2)

        ctk.CTkFrame(self, height=2, fg_color="#1a1e42").pack(fill="x", padx=20, pady=10)

        ctk.CTkLabel(self, text="── Outbreak Threshold ──",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#64748b").pack(padx=20, anchor="w")

        thr_frame = ctk.CTkFrame(self, fg_color="transparent")
        thr_frame.pack(fill="x", padx=20, pady=5)
        thr_frame.grid_columnconfigure(1, weight=1)

        self._add_param_row(thr_frame, "outbreak_z_score", "Z-Score", 0)
        self._add_param_row(thr_frame, "outbreak_rolling_window", "Rolling Window", 1)
        self._add_param_row(thr_frame, "outbreak_min_floor", "Min Floor", 2)

        ctk.CTkFrame(self, height=2, fg_color="#1a1e42").pack(fill="x", padx=20, pady=10)

        self._status_label = ctk.CTkLabel(
            self, text="", font=ctk.CTkFont(size=10), text_color="#475569")
        self._status_label.pack(padx=20, pady=(5, 5))

        ctk.CTkFrame(self, height=2, fg_color="#1a1e42").pack(fill="x", padx=20, pady=10)
        ctk.CTkLabel(self, text="── Alert Preferences (Global) ──",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#64748b").pack(padx=20, anchor="w")

        alert_frame = ctk.CTkFrame(self, fg_color="transparent")
        alert_frame.pack(fill="x", padx=20, pady=5)

        self._alert_vars: Dict[str, ctk.BooleanVar] = {}
        alert_toggles = [
            ("ALERT_ENABLE_CRITICAL", "🔴 Critical Alerts"),
            ("ALERT_ENABLE_HIGH", "🟠 High Alerts"),
            ("ALERT_ENABLE_MEDIUM", "🔵 Medium Alerts"),
            ("ALERT_ENABLE_INFO", "⚪ Info Alerts"),
            ("ALERT_ENABLE_PREDICTIVE", "🔮 Predictive Surge Alerts (ML/SOLVAR)"),
        ]
        for i, (attr_name, label_text) in enumerate(alert_toggles):
            var = ctk.BooleanVar(value=getattr(self.config, attr_name, True))
            self._alert_vars[attr_name] = var
            cb = ctk.CTkCheckBox(
                alert_frame, text=label_text, variable=var,
                font=ctk.CTkFont(size=11), text_color="#94a3b8",
                fg_color="#1e40af", hover_color="#2563eb",
                border_color="#1a1e42", checkmark_color="white",
            )
            cb.grid(row=i, column=0, sticky="w", padx=0, pady=3)

        ctk.CTkFrame(self, height=2, fg_color="#1a1e42").pack(fill="x", padx=20, pady=10)

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=(5, 15))

        ctk.CTkButton(
            btn_frame, text="Reset to Global Defaults", width=170, height=32,
            fg_color="#374151", hover_color="#4b5563",
            font=ctk.CTkFont(size=11), command=self._reset_to_defaults,
        ).pack(side="left", padx=(0, 10))

        ctk.CTkButton(
            btn_frame, text="Save", width=110, height=32,
            fg_color="#1e40af", hover_color="#2563eb",
            font=ctk.CTkFont(size=11, weight="bold"), command=self._save,
        ).pack(side="right")

    def _add_param_row(self, parent, key: str, label: str, row: int):
        ctk.CTkLabel(
            parent, text=f"{label}:", font=ctk.CTkFont(size=11),
            text_color="#94a3b8",
        ).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
        entry = ctk.CTkEntry(
            parent, width=140, height=28, font=ctk.CTkFont(size=11),
            fg_color="#111538", border_color="#1a1e42",
        )
        entry.grid(row=row, column=1, sticky="e", pady=5)
        self._entries[key] = entry

    def _on_mdro_selected(self, selection: str):
        for i, k in enumerate(self._mdro_keys_list):
            d = MDRO_REGISTRY[k]
            if f"{d.display_name} ({k})" == selection:
                self._current_mdro = k
                break
        self._load_values(self._current_mdro)

    def _load_values(self, mdro_key: str):
        override = self.config.mdro_overrides.get(mdro_key, MDROSpecificConfig())

        fallbacks = {
            "learning_rate":            (override.learning_rate,            0.05),
            "max_depth":                (override.max_depth,                2),
            "n_estimators":             (override.n_estimators,             100),
            "outbreak_z_score":         (override.outbreak_z_score,         self.config.OUTBREAK_Z_SCORE),
            "outbreak_rolling_window":  (override.outbreak_rolling_window,  self.config.OUTBREAK_ROLLING_WINDOW),
            "outbreak_min_floor":       (override.outbreak_min_floor,       self.config.OUTBREAK_MIN_FLOOR),
        }

        for key, (val, fb) in fallbacks.items():
            entry = self._entries[key]
            entry.delete(0, "end")
            entry.insert(0, str(val if val is not None else fb))

        has_override = mdro_key in self.config.mdro_overrides
        self._status_label.configure(
            text=("✓ Custom settings loaded" if has_override
                  else "Using global defaults"),
            text_color="#22c55e" if has_override else "#475569",
        )

    def _reset_to_defaults(self):
        self.config.mdro_overrides.pop(self._current_mdro, None)
        self._load_values(self._current_mdro)
        self._status_label.configure(
            text="↩ Reset to global defaults", text_color="#f59e0b")

    def _save(self):
        try:
            def _get(key, cast):
                txt = self._entries[key].get().strip()
                return cast(txt) if txt else None

            new_cfg = MDROSpecificConfig(
                learning_rate=_get("learning_rate", float),
                max_depth=_get("max_depth", int),
                n_estimators=_get("n_estimators", int),
                outbreak_z_score=_get("outbreak_z_score", float),
                outbreak_rolling_window=_get("outbreak_rolling_window", int),
                outbreak_min_floor=_get("outbreak_min_floor", float),
            )

            self.config.mdro_overrides[self._current_mdro] = new_cfg

            defn = MDRO_REGISTRY.get(self._current_mdro)
            name = defn.display_name if defn else self._current_mdro
            self._status_label.configure(
                text=f"✓ Settings saved for {name}", text_color="#22c55e")

            # Save global alert preferences
            for attr_name, var in self._alert_vars.items():
                setattr(self.config, attr_name, var.get())

            if self.on_save_callback:
                self.on_save_callback()

        except (ValueError, TypeError) as e:
            self._status_label.configure(
                text=f"⚠ Invalid input: {e}", text_color="#ef4444")

class SensitivityAnalysisDialog(ctk.CTkToplevel):
    def __init__(self, parent, config: DashboardConfig, on_save_callback=None):
        super().__init__(parent)
        self.title("🧪 Sensitivity & Ablation Analyses")
        self.geometry("460x520")
        self.resizable(False, False)
        try:
            self.attributes("-topmost", True)
        except Exception:
            pass
        self.configure(fg_color="#0f1129")
        self.config = config
        self.on_save_callback = on_save_callback

        ctk.CTkLabel(
            self, text="Select analyses to run on the next Refresh:",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#e2e8f0",
        ).pack(padx=20, pady=(18, 10), anchor="w")

        self._vars: Dict[str, ctk.BooleanVar] = {}
        options = [
            ("RUN_SENSITIVITY_OUTBREAK_THR", "Outbreak Z-score threshold", "(1.0 / 1.5 / 2.0)"),
            ("RUN_SENSITIVITY_DECAY", "Exponential decay half-life", "(20% / 35% / 50% / none)"),
            ("RUN_SENSITIVITY_CORR", "Correlation filter threshold", "(strict / adaptive / loose)"),
            ("RUN_SENSITIVITY_EE_BOUNDS", "EE λ optimization bound", "(narrow / standard / wide)"),
            ("RUN_SENSITIVITY_ENSEMBLE_ABLATION", "Expert ensemble ablation",
             "(ML / ML-EE / Baseline-EE / static / SOLVAR)"),
            ("RUN_SENSITIVITY_DEDUP", "Dedup / colonization-pressure window", "(7d / 14d / 30d)"),
        ]
        for attr, label, note in options:
            var = ctk.BooleanVar(value=getattr(config, attr, False))
            self._vars[attr] = var
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.pack(fill="x", padx=20, pady=4)
            ctk.CTkCheckBox(
                row, text=label, variable=var, font=ctk.CTkFont(size=11),
                text_color="#94a3b8", fg_color="#1e40af", hover_color="#2563eb",
                border_color="#1a1e42", checkmark_color="white",
            ).pack(anchor="w")
            ctk.CTkLabel(
                row, text=f"   {note}", font=ctk.CTkFont(size=9),
                text_color="#475569",
            ).pack(anchor="w")

        ctk.CTkFrame(self, height=2, fg_color="#1a1e42").pack(fill="x", padx=20, pady=(14, 10))

        self._status_label = ctk.CTkLabel(
            self, text="Runs all checked analyses in ONE pass on the next Refresh.",
            font=ctk.CTkFont(size=10), text_color="#475569", wraplength=400)
        self._status_label.pack(padx=20, pady=(0, 10))

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=(0, 15))
        ctk.CTkButton(
            btn_frame, text="Deselect All", width=120, height=32,
            fg_color="#374151", hover_color="#4b5563",
            command=self._deselect_all,
        ).pack(side="left")
        ctk.CTkButton(
            btn_frame, text="Save", width=110, height=32,
            fg_color="#1e40af", hover_color="#2563eb",
            font=ctk.CTkFont(weight="bold"), command=self._save,
        ).pack(side="right")

    def _deselect_all(self):
        for var in self._vars.values():
            var.set(False)

    def _save(self):
        for attr, var in self._vars.items():
            setattr(self.config, attr, var.get())
        n_on = sum(v.get() for v in self._vars.values())
        self._status_label.configure(
            text=f"✓ {n_on} analysis axis(es) enabled — press 'Refresh Analysis' to run.",
            text_color="#22c55e")
        if self.on_save_callback:
            self.on_save_callback()


class MDRODashboardPanel(ctk.CTkFrame):
    def __init__(self, parent, data_manager=None, **kwargs):
        super().__init__(parent, fg_color="#080c20", **kwargs)
        self.data_manager = data_manager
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
        self._chart_tooltip: Optional[ChartInfoTooltip] = None
        self._pipeline_lock = threading.Lock()
        self._is_loading: bool = False

        self._setup_ui()

    def _setup_ui(self):
        sidebar_container = ctk.CTkFrame(self, fg_color="#0f1129", width=280)
        sidebar_container.pack(side="left", fill="y", padx=0, pady=0)
        sidebar_container.pack_propagate(False)
        content_area = ctk.CTkFrame(self, fg_color="#080c20")
        content_area.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        controls_frame = ctk.CTkFrame(sidebar_container, fg_color="transparent")
        controls_frame.pack(fill="x", padx=10, pady=10)

        self._btn_refresh = ctk.CTkButton(
            controls_frame, text="Refresh Analysis",
            fg_color="#1e40af", hover_color="#2563eb", height=32,
            font=ctk.CTkFont(weight="bold"), command=self.refresh_dashboard)
        self._btn_refresh.pack(fill="x", pady=(0, 5))
        ToolTip(self._btn_refresh,
                "Reload data, re-run all statistical\n"
                "indicators, ML models, and forecasts.")

        self._btn_debug_report = ctk.CTkButton(
            controls_frame, text="Debugging Report",
            fg_color="#374151", hover_color="#4b5563", height=30,
            font=ctk.CTkFont(size=12), command=self._generate_debug_report)
        self._btn_debug_report.pack(fill="x", pady=(0, 5))
        ToolTip(self._btn_debug_report,
                "Export a multi-page PDF with ROC curves,\n"
                "PR curves, classification metrics, SHAP\n"
                "explanations, and feature importances\n"
                "for every organism.")

        self._btn_settings = ctk.CTkButton(
            controls_frame, text="Configuration",
            fg_color="#374151", hover_color="#4b5563", height=30,
            font=ctk.CTkFont(size=12), command=self._open_settings_dialog)
        self._btn_settings.pack(fill="x", pady=(0, 5))
        ToolTip(self._btn_settings,
                "Configure per-MDRO ML hyperparameters\n"
                "and outbreak threshold settings.")

        self._btn_sensitivity = ctk.CTkButton(
            controls_frame, text="Sensitivity Analyses",
            fg_color="#374151", hover_color="#4b5563", height=30,
            font=ctk.CTkFont(size=12), command=self._open_sensitivity_dialog)
        self._btn_sensitivity.pack(fill="x", pady=(0, 10))
        ToolTip(self._btn_sensitivity,
                "Toggle which sensitivity/ablation analyses run\n"
                "on the next Refresh. All checked axes complete\n"
                "in a single run — no repeated re-runs needed.")

        filter_grid = ctk.CTkFrame(controls_frame, fg_color="transparent")
        filter_grid.pack(fill="x")

        ctk.CTkLabel(filter_grid, text="Ward", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").grid(row=0, column=0, sticky="w", padx=2)
        ctk.CTkLabel(filter_grid, text="Lookback", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").grid(row=0, column=1, sticky="w", padx=2)

        self._ward_var = ctk.StringVar(value="All")
        self._ward_combo = ctk.CTkComboBox(
            filter_grid, variable=self._ward_var, values=["All"],
            width=120, height=24, font=ctk.CTkFont(size=11),
            fg_color="#111538", border_color="#1a1e42", button_color="#1e40af")
        self._ward_combo.grid(row=1, column=0, padx=2, pady=(0, 8))
        ToolTip(self._ward_combo,
                "Filter to a specific hospital ward.\n'All' = facility-wide.")

        self._lookback_var = ctk.StringVar(value="All")
        self._lookback_combo = ctk.CTkComboBox(
            filter_grid, variable=self._lookback_var,
            values=["7 Days", "30 Days", "60 Days", "90 Days",
                    "6 Months", "1 Year", "2 Years", "All"],
            width=120, height=24, font=ctk.CTkFont(size=11),
            fg_color="#111538", border_color="#1a1e42", button_color="#1e40af")
        self._lookback_combo.grid(row=1, column=1, padx=2, pady=(0, 8))
        ToolTip(self._lookback_combo,
                "How far back to look.\nML models need ≥20 data points.")

        ctk.CTkLabel(filter_grid, text="Aggregation", font=ctk.CTkFont(size=10),
                     text_color="#94a3b8").grid(row=2, column=0, sticky="w", padx=2)

        self._agg_var = ctk.StringVar(value="weekly")
        self._agg_combo = ctk.CTkComboBox(
            filter_grid, variable=self._agg_var,
            values=["daily", "weekly", "monthly"],
            width=250, height=24, font=ctk.CTkFont(size=11),
            fg_color="#111538", border_color="#1a1e42", button_color="#1e40af")
        self._agg_combo.grid(row=3, column=0, columnspan=2, padx=2,
                             pady=(0, 5), sticky="ew")
        ToolTip(self._agg_combo,
                "• Daily: one count per day\n"
                "• Weekly: Tue–Mon totals (pandas 'W-MON' anchor)\n"
                "• Monthly: calendar-month totals")

        self._multihorizon_var = ctk.BooleanVar(value=self.config.INCLUDE_MULTIHORIZON)
        self._multihorizon_check = ctk.CTkCheckBox(
            filter_grid, text="Include Multi-Horizon (t+2, t+3)",
            variable=self._multihorizon_var,
            font=ctk.CTkFont(size=11), text_color="#94a3b8",
            fg_color="#1e40af", hover_color="#2563eb",
            border_color="#1a1e42", checkmark_color="white")
        self._multihorizon_check.grid(row=4, column=0, columnspan=2, padx=2,
                                      pady=(4, 5), sticky="w")
        ToolTip(self._multihorizon_check,
                "Ticked: evaluate & report t+2 and t+3 forecast\n"
                "horizons (adds Page 4 to the PDF and extra text\n"
                "metrics).\n\n"
                "Unticked: only t+1 is computed — faster analysis\n"
                "and quicker report/text generation.")

        self._ml_status_frame = ctk.CTkFrame(controls_frame, fg_color="transparent")
        self._ml_status_frame.pack(fill="x", pady=(5, 0))
        ml_ok = HAS_SKLEARN
        ml_text = "⚡ ML Engine: Active" if ml_ok else "⚠ ML Engine: Not Available"
        ml_color = "#22c55e" if ml_ok else "#f59e0b"
        self._ml_status_label = ctk.CTkLabel(
            self._ml_status_frame, text=ml_text,
            font=ctk.CTkFont(size=10, weight="bold"), text_color=ml_color)
        self._ml_status_label.pack(anchor="w")
        shap_tag = " + SHAP" if HAS_SHAP else ""
        xgb_tag = " + XGBoost" if HAS_XGB else ""
        ToolTip(self._ml_status_label,
                f"ML Pipeline: SOLVAR Hybrid EE + GBM{xgb_tag}{shap_tag}\n"
                "Requires: scikit-learn (+ optional xgboost, shap)")
        if not ml_ok:
            ctk.CTkLabel(self._ml_status_frame,
                         text="pip install scikit-learn xgboost shap",
                         font=ctk.CTkFont(size=9),
                         text_color="#475569").pack(anchor="w")

        ctk.CTkFrame(sidebar_container, height=2,
                     fg_color="#1a1e42").pack(fill="x", pady=5)
        ctk.CTkLabel(sidebar_container, text="ORGANISMS",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color="#64748b").pack(padx=10, pady=(5, 5), anchor="w")

        self._organism_list_frame = ctk.CTkScrollableFrame(
            sidebar_container, fg_color="transparent")
        self._organism_list_frame.pack(fill="both", expand=True, padx=5, pady=0)

        self._btn_overview = ctk.CTkButton(
            self._organism_list_frame, text="  ◎  Overview", anchor="w",
            height=36, fg_color="#111538", hover_color="#1e293b",
            text_color="#94a3b8", font=ctk.CTkFont(size=12),
            command=lambda: self._select_organism("OVERVIEW"))
        self._btn_overview.pack(fill="x", pady=(2, 10))

        self._organism_cards = {}
        for mdro_key, defn in MDRO_REGISTRY.items():
            card = OrganismSidebarCard(
                self._organism_list_frame, mdro_key=mdro_key,
                defn=defn, command=self._select_organism)
            card.pack(fill="x", pady=2, ipady=0)
            self._organism_cards[mdro_key] = card
            ToolTip(card, f"{defn.full_name}\n\nClick for detailed analysis.")

        ctk.CTkFrame(sidebar_container, height=2,
                     fg_color="#1a1e42").pack(fill="x", pady=5)

        self._perf_panel = CollapsiblePerformancePanel(sidebar_container)
        self._perf_panel.pack(fill="x", padx=5, pady=(0, 5))
        ToolTip(self._perf_panel.header_frame,
                "Walk-forward classification metrics:\n"
                "AUROC, AUPRC, Sensitivity, Specificity, F1\n\n"
                "Evaluates the ML model's ability to predict\n"
                "outbreak periods (cases ≥ dynamic threshold).\n\n"
                "Click to expand/collapse.")

        self._alerts_panel = CollapsibleAlertsPanel(sidebar_container)
        self._alerts_panel.pack(side="bottom", fill="x", padx=5, pady=10)

        self._chart_frame = ctk.CTkFrame(content_area, fg_color="#080c20")
        self._chart_frame.pack(fill="both", expand=True)
        self._placeholder = ctk.CTkLabel(
            self._chart_frame,
            text="Press REFRESH ANALYSIS to load data.",
            font=ctk.CTkFont(size=14), text_color="#475569")
        self._placeholder.pack(expand=True)

    def _show_loading(self):
        self._is_loading = True
        for w in self._chart_frame.winfo_children():
            w.destroy()
        self._loading_label = ctk.CTkLabel(
            self._chart_frame,
            text="⏳  Running analysis pipeline…\n\n"
                 "Statistical indicators + ML training + Walk-forward evaluation\n"
                 "This may take a few seconds.",
            font=ctk.CTkFont(size=14), text_color="#f59e0b", justify="center")
        self._loading_label.pack(expand=True)
        self._btn_refresh.configure(state="disabled", text="⏳ RUNNING…")
        self._btn_settings.configure(state="disabled")

    def _hide_loading(self):
        self._is_loading = False
        self._btn_refresh.configure(state="normal", text="Refresh Analysis")
        self._btn_settings.configure(state="normal")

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
                card.update_stats(info.get("current_period", 0), info.get("change", 0),
                                  info.get("change_pct", 0))
            data = self._build_sparkline_data(mdro_key)
            if data is not None:
                card.update_sparkline(data)

    def _update_alerts_panel(self, alerts):
        self._alerts_panel.update_alerts(alerts)

    def _update_perf_display(self):
        if self._pipeline_results is None:
            self._perf_panel.update_metrics(
                "Run analysis first", text_color="#475569")
            return

        mk = self._selected_mdro
        if mk == "OVERVIEW":
            ind_dict = self._pipeline_results.get("indicators", {})
            lines = []
            valid_count = 0
            for k, defn in MDRO_REGISTRY.items():
                cls_m_ov = ind_dict.get(k, {}).get("classification_metrics")
                ee_e_ov = ind_dict.get(k, {}).get("ee_evaluation")
                ml_parts = []
                ee_parts = []
                if cls_m_ov and cls_m_ov.is_valid and cls_m_ov.auroc is not None:
                    ml_parts.append(f"AUC={cls_m_ov.auroc:.2f}")
                    if cls_m_ov.f1 is not None:
                        ml_parts.append(f"F1={cls_m_ov.f1:.2f}")
                    valid_count += 1
                if ee_e_ov and ee_e_ov.is_valid:
                    if ee_e_ov.rmse is not None:
                        ee_parts.append(f"RMSE={ee_e_ov.rmse:.2f}")
                    if ee_e_ov.auroc_ee is not None:
                        ee_parts.append(f"EE AUC={ee_e_ov.auroc_ee:.2f}")
                    if ee_e_ov.auprc_ee is not None:
                        ee_parts.append(f"AUPRC={ee_e_ov.auprc_ee:.2f}")
                    if ee_e_ov.specificity_ee is not None:
                        ee_parts.append(f"Spec={ee_e_ov.specificity_ee:.2f}")
                if ml_parts or ee_parts:
                    line = f"{defn.display_name}: "
                    if ml_parts:
                        line += "ML[" + " ".join(ml_parts) + "]"
                    if ml_parts and ee_parts:
                        line += "  "
                    if ee_parts:
                        line += "EE[" + " ".join(ee_parts) + "]"
                    lines.append(line)
            if lines:
                badge = f"{valid_count}/{len(MDRO_REGISTRY)}"
                self._perf_panel.update_metrics(
                    "\n".join(lines), text_color="#94a3b8",
                    badge_text=badge, badge_color="#22c55e")
            else:
                self._perf_panel.update_metrics(
                    "No classification data", text_color="#475569")
            return

        ind = self._pipeline_results.get("indicators", {}).get(mk, {})
        cls_m = ind.get("classification_metrics")

        if cls_m is None or not cls_m.is_valid:
            self._perf_panel.update_metrics(
                "Insufficient data for classification\nevaluation (need outbreaks in window)",
                text_color="#475569")
            return

        parts = []

        def get_ci(y_t, y_s, m_fn, null_v=0.5):
            if y_t is None or y_s is None or not HAS_SKLEARN: return ""
            lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, m_fn, null_val=null_v)
            return f" (95% CI: {lo:.3f}-{hi:.3f})" if lo is not None else ""

        def sens_fn(y, p):
            tn, fp, fn, tp = confusion_matrix(y, p >= (cls_m.calibrated_threshold or 0.5), labels=[0, 1]).ravel()
            return tp / max(tp + fn, 1)

        def spec_fn(y, p):
            tn, fp, fn, tp = confusion_matrix(y, p >= (cls_m.calibrated_threshold or 0.5), labels=[0, 1]).ravel()
            return tn / max(tn + fp, 1)

        parts.append("── ML Outbreak Classifier ──")
        if cls_m.auroc is not None:
            ci = get_ci(cls_m.val_y_true, cls_m.val_y_scores, roc_auc_score, 0.5)
            parts.append(f"AUROC: {cls_m.auroc:.3f}{ci}")
        if cls_m.auprc is not None:
            ci = get_ci(cls_m.val_y_true, cls_m.val_y_scores, average_precision_score, 0.0)
            parts.append(f"AUPRC: {cls_m.auprc:.3f}{ci}")
        if cls_m.sensitivity is not None:
            ci = get_ci(cls_m.val_y_true, cls_m.val_y_scores, sens_fn, 0.0)
            parts.append(f"Sensitivity: {cls_m.sensitivity:.3f}{ci}")
        if cls_m.specificity is not None:
            ci = get_ci(cls_m.val_y_true, cls_m.val_y_scores, spec_fn, 0.0)
            parts.append(f"Specificity: {cls_m.specificity:.3f}{ci}")
        if cls_m.f1 is not None:
            parts.append(f"F1-Score: {cls_m.f1:.3f}")
        if cls_m.ppv is not None:
            parts.append(f"PPV: {cls_m.ppv:.3f}")
        if cls_m.npv is not None:
            parts.append(f"NPV: {cls_m.npv:.3f}")
        if cls_m.calibrated_threshold is not None:
            parts.append(f"Decision cutoff: {cls_m.calibrated_threshold:.2f} (train-only)")
        else:
            parts.append(f"Threshold: {cls_m.outbreak_threshold:.1f} (raw)")
        parts.append(f"({cls_m.n_validation} periods, {cls_m.n_outbreaks} outbreaks)")

        ee_e = ind.get("ee_evaluation")
        if ee_e is not None and ee_e.is_valid:
            parts.append("")
            parts.append("── Endemic-Epidemic Model ──")
            parts.append("  (Negative Binomial Probability)")
            if ee_e.rmse is not None:
                parts.append(f"RMSE: {ee_e.rmse:.3f}")
            if ee_e.mae is not None:
                parts.append(f"MAE: {ee_e.mae:.3f}")

            def ee_sens_fn(y, p):
                tn, fp, fn, tp = confusion_matrix(y, p >= (ee_e.calibrated_threshold_ee or 0.5), labels=[0, 1]).ravel()
                return tp / max(tp + fn, 1)

            def ee_spec_fn(y, p):
                tn, fp, fn, tp = confusion_matrix(y, p >= (ee_e.calibrated_threshold_ee or 0.5), labels=[0, 1]).ravel()
                return tn / max(tn + fp, 1)

            if ee_e.auroc_ee is not None:
                ci = get_ci(ee_e.val_outbreak_true, ee_e.val_outbreak_prob, roc_auc_score, 0.5)
                parts.append(f"AUROC (EE): {ee_e.auroc_ee:.3f}{ci}")
            if ee_e.auprc_ee is not None:
                ci = get_ci(ee_e.val_outbreak_true, ee_e.val_outbreak_prob, average_precision_score, 0.0)
                parts.append(f"AUPRC (EE): {ee_e.auprc_ee:.3f}{ci}")
            if ee_e.f1_ee is not None:
                parts.append(f"F1 (EE): {ee_e.f1_ee:.3f}")
            if ee_e.sensitivity_ee is not None:
                ci = get_ci(ee_e.val_outbreak_true, ee_e.val_outbreak_prob, ee_sens_fn, 0.0)
                parts.append(f"Sensitivity: {ee_e.sensitivity_ee:.3f}{ci}")
            if ee_e.specificity_ee is not None:
                ci = get_ci(ee_e.val_outbreak_true, ee_e.val_outbreak_prob, ee_spec_fn, 0.0)
                parts.append(f"Specificity: {ee_e.specificity_ee:.3f}{ci}")
            if ee_e.ppv_ee is not None:
                parts.append(f"PPV: {ee_e.ppv_ee:.3f}")
            if ee_e.npv_ee is not None:
                parts.append(f"NPV: {ee_e.npv_ee:.3f}")
            if ee_e.calibrated_threshold_ee is not None:
                parts.append(
                    f"Decision P(outbreak): "
                    f"{ee_e.calibrated_threshold_ee:.3f}")
            parts.append(f"Outbreak threshold: {ee_e.outbreak_threshold:.1f} cases")
            parts.append(f"Mean λ (Epidemic): {ee_e.lambda_used:.3f}")
            parts.append(f"Mean α (Dispersion): {ee_e.alpha_used:.3f}")

        primary = cls_m.auroc if cls_m.auroc is not None else (cls_m.f1 or 0)
        if primary >= 0.80:
            tc = "#22c55e"
            badge_t, badge_c = "GOOD", "#22c55e"
        elif primary >= 0.60:
            tc = "#f59e0b"
            badge_t, badge_c = "FAIR", "#f59e0b"
        else:
            tc = "#ef4444"
            badge_t, badge_c = "POOR", "#ef4444"

        self._perf_panel.update_metrics(
            "\n".join(parts), text_color=tc,
            badge_text=badge_t, badge_color=badge_c)

    def _select_organism(self, mdro_key):
        self._selected_mdro = mdro_key
        for key, card in self._organism_cards.items():
            card.set_selected(key == mdro_key)
        if mdro_key == "OVERVIEW":
            self._btn_overview.configure(fg_color="#1e293b", text_color="#e2e8f0")
        else:
            self._btn_overview.configure(fg_color="#111538", text_color="#94a3b8")
        self._update_perf_display()
        self._render_charts()

    def _close_old_figures(self):
        for fig in self._figures:
            plt.close(fig)
        self._figures.clear()

    def _render_charts(self):
        for w in self._chart_frame.winfo_children():
            w.destroy()
        self._close_old_figures()
        self._chart_tooltip = None

        if self._pipeline_results is None:
            ctk.CTkLabel(self._chart_frame, text="No data loaded. Press Refresh.",
                         text_color="#475569", font=ctk.CTkFont(size=14)).pack(expand=True)
            return

        ts_dict = self._pipeline_results.get("time_series", {})
        ind_dict = self._pipeline_results.get("indicators", {})
        ip_dict = self._pipeline_results.get("incomplete_period_info", {})
        cases = self.forecaster.mdro_cases

        try:
            if self._selected_mdro == "OVERVIEW":
                fig, axes_map = self.renderer.render_overview_dashboard(
                    ts_dict, ind_dict, incomplete_period_info=ip_dict)
            else:
                mk = self._selected_mdro
                ts = ts_dict.get(mk); ind = ind_dict.get(mk, {})
                if ts is None or ts.empty or not ind:
                    ctk.CTkLabel(self._chart_frame, text=f"No data available for {mk}",
                                 text_color="#475569", font=ctk.CTkFont(size=14)).pack(expand=True)
                    return
                dates = ts["date"].values; ip_info = ip_dict.get(mk)
                fig, axes_map = self.renderer.render_full_dashboard(
                    mdro_key=mk, dates=dates, indicators=ind,
                    mdro_cases=cases, aggregation=self._selected_aggregation,
                    incomplete_period_info=ip_info)

            self._figures.append(fig)
            canvas = FigureCanvasTkAgg(fig, master=self._chart_frame)
            canvas.draw()
            cw = canvas.get_tk_widget()
            cw.pack(fill="both", expand=True)

            tip_mgr = ChartInfoTooltip(fig, cw)
            for key, ax in axes_map.items():
                ik = key
                if ik.startswith("overview_"):
                    ik = "stock_chart"
                if ik in CHART_INFO_TEXTS:
                    tip_mgr.register(ax, CHART_INFO_TEXTS[ik])
            self._chart_tooltip = tip_mgr

        except Exception as e:
            logger.error(f"Dashboard render error: {e}", exc_info=True)
            ctk.CTkLabel(self._chart_frame, text=f"Render error: {str(e)[:100]}",
                         text_color="#ef4444", font=ctk.CTkFont(size=12)).pack(expand=True)

    def _run_pipeline_in_thread(self, work_df):
        try:
            aggregation = self._selected_aggregation
            lookback = self._selected_lookback
            ward = self._selected_ward
            ward = ward if ward and ward != "All" else None

            with self._pipeline_lock:
                results = self.forecaster.run_pipeline(
                    df=work_df, aggregation=aggregation,
                    lookback_days=lookback, ward_filter=ward)

            self.after(0, lambda r=results: self._on_pipeline_complete(r))
        except Exception as e:
            logger.error(f"Pipeline thread error: {e}", exc_info=True)
            self.after(0, lambda err=str(e): self._on_pipeline_error(err))

    def _on_pipeline_complete(self, results):
        self._hide_loading()
        self._pipeline_results = results

        summary = results.get("summary", {})
        alerts = results.get("alerts", [])

        if HAS_SKLEARN and self.config.ML_ENABLED:
            ml_res = results.get("ml_results")
            if ml_res and ml_res.get("ml_forecasts"):
                n = len(ml_res["ml_forecasts"])
                shap_tag = " + SHAP" if ml_res.get("shap_explanations") else ""
                cls_dict = ml_res.get("classification_metrics", {})
                n_cls = sum(1 for cm in cls_dict.values() if cm and cm.is_valid)
                cls_tag = f" | {n_cls} classified" if n_cls > 0 else ""
                self._ml_status_label.configure(
                    text=f"⚡ {n} models trained{shap_tag}{cls_tag}",
                    text_color="#22c55e")
            else:
                indicators = results.get("indicators", {})
                sparse_count = sum(
                    1 for k, ind in indicators.items()
                    if not k.startswith("_") and ind.get("is_sparse", True)
                )
                total = sum(1 for k in indicators if not k.startswith("_"))
                if sparse_count == total:
                    hint = "⚠ ML: All series too sparse — try longer lookback or weekly aggregation"
                else:
                    hint = "⚠ ML: Insufficient data points — increase lookback window"
                self._ml_status_label.configure(text=hint, text_color="#f59e0b")

        self._update_sidebar_cards(summary)
        self._update_alerts_panel(alerts)
        self._update_perf_display()

        max_date = results.get("max_data_date")
        if max_date is not None:
            days_old = (pd.Timestamp.now().normalize() - max_date).days
            if days_old > 0:
                staleness = f"⚠ Data as of {max_date.strftime('%d %b %Y')} ({days_old}d ago)"
                color = "#f59e0b" if days_old <= 7 else "#ef4444"
            else:
                staleness = f"✓ Data current: {max_date.strftime('%d %b %Y')}"
                color = "#22c55e"
            self._ml_status_label.configure(
                text=self._ml_status_label.cget("text") + f"\n{staleness}",
                text_color=color)

        self._render_charts()

    def _on_pipeline_error(self, error_msg):
        self._hide_loading()
        for w in self._chart_frame.winfo_children():
            w.destroy()
        ctk.CTkLabel(self._chart_frame, text=f"Pipeline error:\n{error_msg[:200]}",
                     text_color="#ef4444", font=ctk.CTkFont(size=13), justify="center").pack(expand=True)

    def _open_settings_dialog(self):
        MDROSettingsDialog(self, config=self.config, on_save_callback=None)

    def _open_sensitivity_dialog(self):
        SensitivityAnalysisDialog(self, config=self.config, on_save_callback=None)

    def _show_message_dialog(self, title: str, message: str, color: str = "#e2e8f0"):
        dialog = ctk.CTkToplevel(self)
        dialog.title(title)
        dialog.geometry("450x200")
        dialog.resizable(False, False)
        try:
            dialog.attributes("-topmost", True)
        except Exception:
            pass
        ctk.CTkLabel(
            dialog, text=title,
            font=ctk.CTkFont(size=16, weight="bold"), text_color=color,
        ).pack(pady=(25, 5))
        ctk.CTkLabel(
            dialog, text=message,
            font=ctk.CTkFont(size=11), text_color="#94a3b8",
            wraplength=400, justify="center",
        ).pack(pady=(0, 15))
        ctk.CTkButton(
            dialog, text="OK", width=100, height=30,
            fg_color="#1e40af", hover_color="#2563eb",
            command=dialog.destroy,
        ).pack(pady=(0, 10))

    @staticmethod
    def _bootstrap_metric_ci(y_true, y_scores, metric_fn,
                             n_boot=2000, ci_level=0.95,
                             null_val=0.5, seed=42):
        rng = np.random.default_rng(seed)
        n = len(y_true)
        if n < 5:
            return None, None, None
        boot_vals = []
        for _ in range(n_boot):
            idx = rng.choice(n, size=n, replace=True)
            if len(np.unique(y_true[idx])) < 2:
                continue
            try:
                boot_vals.append(float(metric_fn(y_true[idx], y_scores[idx])))
            except Exception:
                continue
        if len(boot_vals) < 50:
            return None, None, None
        arr = np.array(boot_vals)
        alpha = (1 - ci_level) / 2
        lo = float(np.percentile(arr, alpha * 100))
        hi = float(np.percentile(arr, (1 - alpha) * 100))
        p_val = float(np.mean(arr <= null_val))
        return lo, hi, p_val

    def _render_attrition_flowchart(self, pdf, fig_dir, save_fn):
        from matplotlib.patches import FancyBboxPatch

        mdro_cases = self.forecaster.mdro_cases
        total_records = len(self._last_df) if self._last_df is not None else 0
        total_mdro = len(mdro_cases) if mdro_cases is not None and not mdro_cases.empty else 0
        per_mdro = (mdro_cases.groupby("mdro_type").size().to_dict()
                    if mdro_cases is not None and not mdro_cases.empty else {})
        total_incident = (int(mdro_cases["is_incident"].sum())
                          if mdro_cases is not None and not mdro_cases.empty else 0)
        per_mdro_incident = (
            mdro_cases[mdro_cases["is_incident"]].groupby("mdro_type").size().to_dict()
            if mdro_cases is not None and not mdro_cases.empty else {})
        ts_dict = self._pipeline_results.get("time_series", {}) if self._pipeline_results else {}
        total_analyzed = sum(int(ts["count"].sum()) for ts in ts_dict.values())

        fig = plt.figure(figsize=(11, 8.5))
        fig.patch.set_facecolor("#FFFFFF")
        ax = fig.add_subplot(111)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 14)
        ax.axis("off")
        ax.set_facecolor("#FFFFFF")

        fig.suptitle("Data Attrition Flowchart", fontsize=18,
                     fontweight="bold", color="#1A1A2E", y=0.96)

        BOX_COLOR = "#E8EAF6"
        BOX_EDGE = "#5C6BC0"
        MDRO_COLOR = "#FFF3E0"
        MDRO_EDGE = "#FB8C00"
        FINAL_COLOR = "#E8F5E9"
        FINAL_EDGE = "#43A047"
        TEXT_DARK = "#1A1A2E"
        ARROW_COLOR = "#78909C"

        def draw_box(x, y, w, h, text, fc=BOX_COLOR, ec=BOX_EDGE, fontsize=10):
            patch = FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h,
                boxstyle="round,pad=0.15", facecolor=fc, edgecolor=ec,
                linewidth=1.5, transform=ax.transData, zorder=3)
            ax.add_patch(patch)
            ax.text(x, y, text, ha="center", va="center",
                    fontsize=fontsize, color=TEXT_DARK, fontweight="bold",
                    zorder=4, wrap=True)

        def draw_arrow(x1, y1, x2, y2):
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="-|>", color=ARROW_COLOR,
                                        lw=1.5, mutation_scale=15),
                        zorder=2)

        draw_box(5, 12.8, 4.5, 0.8,
                 f"Total Lab Records Loaded\nn = {total_records:,}")

        draw_arrow(5, 12.4, 5, 11.5)

        excluded = total_records - total_mdro
        draw_box(5, 11.1, 4.5, 0.8,
                 f"Identified as MDRO Cases\nn = {total_mdro:,}")
        draw_box(8.5, 11.7, 2.5, 0.6,
                 f"Non-MDRO excluded\nn = {excluded:,}",
                 fc="#FFEBEE", ec="#E53935", fontsize=8)
        draw_arrow(6.5, 12.0, 7.25, 11.7)

        draw_arrow(5, 10.7, 5, 10.0)

        mdro_keys = list(MDRO_REGISTRY.keys())
        n_mdro = len(mdro_keys)
        total_width = 9.0
        box_w = min(1.3, total_width / n_mdro - 0.1)
        start_x = 5 - (n_mdro - 1) * (box_w + 0.15) / 2

        y_mdro = 9.0
        ax.text(5, 9.8, "Per-MDRO Breakdown (all matches, before dedup)",
                ha="center", va="center", fontsize=9, color="#4A4A6A",
                fontstyle="italic")

        for i, mk in enumerate(mdro_keys):
            defn = MDRO_REGISTRY[mk]
            cx = start_x + i * (box_w + 0.15)
            count = per_mdro.get(mk, 0)
            draw_box(cx, y_mdro, box_w, 0.7,
                     f"{defn.display_name}\n{count:,}",
                     fc=MDRO_COLOR, ec=MDRO_EDGE, fontsize=7)
            draw_arrow(5, 10.0, cx, y_mdro + 0.35)

        y_merge = 8.0
        for i, mk in enumerate(mdro_keys):
            cx = start_x + i * (box_w + 0.15)
            draw_arrow(cx, y_mdro - 0.35, 5, y_merge + 0.4)

        dup_removed = total_mdro - total_incident
        draw_box(5, y_merge, 4.5, 0.8,
                 f"Deduplicated Incident Cases\nn = {total_incident:,}")
        draw_box(8.5, y_merge + 0.6, 2.5, 0.6,
                 f"Duplicates removed\nn = {dup_removed:,}",
                 fc="#FFEBEE", ec="#E53935", fontsize=8)
        draw_arrow(6.5, y_merge + 0.3, 7.25, y_merge + 0.6)

        draw_arrow(5, y_merge - 0.4, 5, y_merge - 1.2)

        y_inc = y_merge - 1.8
        ax.text(5, y_inc + 0.6, "Per-MDRO Incident Cases (post-dedup)",
                ha="center", va="center", fontsize=9, color="#4A4A6A",
                fontstyle="italic")
        for i, mk in enumerate(mdro_keys):
            defn = MDRO_REGISTRY[mk]
            cx = start_x + i * (box_w + 0.15)
            count = per_mdro_incident.get(mk, 0)
            draw_box(cx, y_inc, box_w, 0.6,
                     f"{defn.display_name}\n{count:,}",
                     fc="#E3F2FD", ec="#1E88E5", fontsize=7)

        y_final = y_inc - 1.3
        ax.text(5, y_final + 0.55, "Final Analyzed Cases (Incomplete Period Removed)",
                ha="center", va="center", fontsize=9, color="#4A4A6A",
                fontstyle="italic")
        ip_dict = self._pipeline_results.get("incomplete_period_info", {})
        total_censored = 0
        for i, mk in enumerate(mdro_keys):
            cx = start_x + i * (box_w + 0.15)
            draw_arrow(cx, y_inc - 0.35, cx, y_final + 0.35)
            ts = ts_dict.get(mk)
            final_count = int(ts["count"].sum()) if ts is not None else 0
            censored_count = int(ip_dict.get(mk, {}).get("count", 0))
            total_censored += censored_count
            draw_box(cx, y_final, box_w, 0.6,
                     f"Analyzed: {final_count:,}\n(-{censored_count} censored)",
                     fc=FINAL_COLOR, ec=FINAL_EDGE, fontsize=6)

        y_total_final = y_final - 1.2
        for i, mk in enumerate(mdro_keys):
            cx = start_x + i * (box_w + 0.15)
            draw_arrow(cx, y_final - 0.35, 5, y_total_final + 0.4)

        draw_box(5, y_total_final, 5.0, 0.8,
                 f"Total Analyzed Cases\nn = {total_analyzed:,}",
                 fc=FINAL_COLOR, ec=FINAL_EDGE)
        draw_box(8.5, y_total_final + 0.6, 2.5, 0.6,
                 f"Right-censored removed\nn = {total_censored:,}",
                 fc="#FFEBEE", ec="#E53935", fontsize=8)
        draw_arrow(6.5, y_total_final + 0.3, 7.25, y_total_final + 0.6)

        agg = self._selected_aggregation
        lookback = self._selected_lookback
        ward = self._selected_ward
        ax.text(5, y_total_final - 0.8,
                f"Aggregation: {agg}  |  Lookback: {lookback} days  |  Ward: {ward}",
                ha="center", va="center", fontsize=8, color="#8A8AA0")

        save_fn(fig, "data_attrition_flowchart", pdf)
        plt.close(fig)

    def _render_sensitivity_pages(self, pdf, save_fn, sensitivity_results: Dict[str, Any]):
        R_BG, R_TEXT = "#FFFFFF", "#1A1A2E"
        csv_rows: List[List[Any]] = [[
            "Axis", "Organism", "Setting", "N_Validation", "N_Outbreaks",
            "AUROC", "AUROC_CI_lo", "AUROC_CI_hi",
            "AUPRC", "AUPRC_CI_lo", "AUPRC_CI_hi",
            "Sensitivity", "Sensitivity_CI_lo", "Sensitivity_CI_hi",
            "Specificity", "Specificity_CI_lo", "Specificity_CI_hi",
        ]]
        axis_titles = {
            "outbreak_threshold": "Sensitivity Analysis — Outbreak Definition Threshold (Supp. Table 3)",
            "decay_halflife": "Sensitivity Analysis — Exponential Time-Decay Half-Life (Supp. Table 4)",
            "correlation_filter": "Sensitivity Analysis — Feature Correlation Filter (Supp. Table 5)",
            "ee_bounds": "Sensitivity Analysis — EE λ Optimization Bounds (Supp. Table 6)",
            "ensemble_ablation": "Ensemble Ablation — Individual Experts vs. Full SOLVAR (Table 4 / Supp. Table 7)",
            "dedup_window": "Sensitivity Analysis — Deduplication / CP Window (Supp. Table 2)",
        }

        def _fmt(v, nd=3):
            return f"{v:.{nd}f}" if isinstance(v, (int, float)) and v is not None else "N/A"

        def _ci(lo, hi, nd=3):
            return f"({_fmt(lo, nd)}-{_fmt(hi, nd)})" if lo is not None and hi is not None else ""

        for axis_key, per_organism in sensitivity_results.items():
            title = axis_titles.get(axis_key, axis_key)
            fig = plt.figure(figsize=(11, 8.5))
            fig.patch.set_facecolor(R_BG)
            fig.suptitle(title, fontsize=14, fontweight="bold", color=R_TEXT, y=0.97)
            ax = fig.add_subplot(111)
            ax.axis("off")

            lines = [f"  {'Organism':<10s}{'Setting':<32s}{'AUROC':>10s}{'AUPRC':>10s}{'Sens':>8s}{'Spec':>8s}",
                     "  " + "─" * 78]
            for organism, settings in per_organism.items():
                defn = MDRO_REGISTRY.get(organism)
                disp = defn.display_name if defn else organism
                for setting, row in settings.items():
                    lines.append(
                        f"  {disp:<10s}{setting:<32s}{_fmt(row.get('auroc')):>10s}"
                        f"{_fmt(row.get('auprc')):>10s}{_fmt(row.get('sens')):>8s}"
                        f"{_fmt(row.get('spec')):>8s}")
                    lines.append(
                        f"  {'':<10s}{'':<32s}{_ci(row.get('auroc_lo'), row.get('auroc_hi')):>10s}"
                        f"{_ci(row.get('auprc_lo'), row.get('auprc_hi')):>10s}")
                    csv_rows.append([
                        axis_key, disp, setting, row.get("n_validation"), row.get("n_outbreaks"),
                        row.get("auroc"), row.get("auroc_lo"), row.get("auroc_hi"),
                        row.get("auprc"), row.get("auprc_lo"), row.get("auprc_hi"),
                        row.get("sens"), row.get("sens_lo"), row.get("sens_hi"),
                        row.get("spec"), row.get("spec_lo"), row.get("spec_hi"),
                    ])
                lines.append("")

            ax.text(0.02, 0.93, "\n".join(lines), transform=ax.transAxes,
                    fontsize=7.5, fontfamily="monospace", color=R_TEXT,
                    va="top", ha="left")
            save_fn(fig, f"sensitivity_{axis_key}", pdf)
            plt.close(fig)
        return csv_rows

    def _write_sensitivity_text_log(self, f, sensitivity_results: Dict[str, Any]):
        if not sensitivity_results:
            return
        f.write("\n\n=========================================\n")
        f.write(" SENSITIVITY & ABLATION ANALYSES\n")
        f.write("=========================================\n\n")

        def _fmt(v, nd=4):
            return f"{v:.{nd}f}" if isinstance(v, (int, float)) and v is not None else "N/A"

        for axis_key, per_organism in sensitivity_results.items():
            f.write(f"[{axis_key.upper()}]\n")
            for organism, settings in per_organism.items():
                defn = MDRO_REGISTRY.get(organism)
                disp = defn.display_name if defn else organism
                f.write(f"  --- {disp} ---\n")
                for setting, row in settings.items():
                    f.write(f"    {setting}:\n")
                    f.write(f"      N={row.get('n_validation')}, Outbreaks={row.get('n_outbreaks')}\n")
                    f.write(f"      AUROC: {_fmt(row.get('auroc'))} "
                            f"(95% CI: {_fmt(row.get('auroc_lo'))}-{_fmt(row.get('auroc_hi'))})\n")
                    f.write(f"      AUPRC: {_fmt(row.get('auprc'))} "
                            f"(95% CI: {_fmt(row.get('auprc_lo'))}-{_fmt(row.get('auprc_hi'))})\n")
                    f.write(f"      Sensitivity: {_fmt(row.get('sens'))} "
                            f"(95% CI: {_fmt(row.get('sens_lo'))}-{_fmt(row.get('sens_hi'))})\n")
                    f.write(f"      Specificity: {_fmt(row.get('spec'))} "
                            f"(95% CI: {_fmt(row.get('spec_lo'))}-{_fmt(row.get('spec_hi'))})\n")
                    if row.get("mean_lambda") is not None:
                        f.write(f"      Mean lambda: {_fmt(row.get('mean_lambda'))}\n")
                f.write("\n")
            f.write("\n")

    def _generate_debug_report(self):
        from tkinter import filedialog as fd
        from matplotlib.backends.backend_pdf import PdfPages

        if self._pipeline_results is None:
            self._show_message_dialog(
                "No Data",
                "Run the analysis pipeline first\n"
                "before generating a debug report.",
                color="#f59e0b",
            )
            return

        filepath = fd.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
            title="Save Debug Report As",
            initialfile=(
                f"mdro_debug_report_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            ),
        )
        if not filepath:
            return

        fig_dir = os.path.splitext(filepath)[0] + "_figures"
        os.makedirs(fig_dir, exist_ok=True)

        FIG_DPI = 300
        FIG_SIZE = (11, 8.5)

        def save_figure(fig, name, pdf_handle):
            pdf_handle.savefig(fig)
            fig.savefig(
                os.path.join(fig_dir, f"{name}.png"),
                dpi=FIG_DPI, bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')
            fig.savefig(
                os.path.join(fig_dir, f"{name}.svg"),
                bbox_inches='tight',
                facecolor=fig.get_facecolor(), edgecolor='none')

        indicators = self._pipeline_results.get("indicators", {})
        ml_results = self._pipeline_results.get("ml_results")
        shap_dict = ml_results.get("shap_explanations", {}) if ml_results else {}
        quantile_fc_dict = ml_results.get("quantile_forecasts", {}) if ml_results else {}
        corr_dict = ml_results.get("feature_correlation_matrix", {}) if ml_results else {}
        beta_stats_dict = ml_results.get("beta_t_stats", {}) if ml_results else {}
        standalone_ee_dict = ml_results.get("standalone_ee_metrics", {}) if ml_results else {}
        naive_dict = ml_results.get("naive_metrics", {}) if ml_results else {}
        arima_dict = ml_results.get("arima_metrics", {}) if ml_results else {}
        glm_dict = ml_results.get("glm_metrics", {}) if ml_results else {}
        ts_dict = self._pipeline_results.get("time_series", {})
        max_date = self._pipeline_results.get("max_data_date")
        sensitivity_results = self._pipeline_results.get("sensitivity_results") or {}

        R_BG = "#FFFFFF"
        R_BG2 = "#FFFFFF"
        R_TEXT = "#000000"
        R_TEXT2 = "#333333"
        R_MUTED = "#808080"
        R_GRID = "#000000"
        R_CARD = "#F2F2F2"
        R_POS = "#00A087"
        R_NEG = "#E64B35"

        def report_style_ax(ax, title="", integer_y=True):
            ax.set_facecolor(R_BG2)
            ax.tick_params(colors=R_TEXT2, labelsize=8,
                           direction="out", length=3, width=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(R_GRID)
            ax.spines["bottom"].set_color(R_GRID)
            ax.spines["left"].set_linewidth(0.8)
            ax.spines["bottom"].set_linewidth(0.8)
            ax.grid(False)
            if title:
                ax.set_title(title, color=R_TEXT, fontsize=10,
                             fontweight="bold", pad=8, loc="left")
            if integer_y:
                ax.yaxis.set_major_locator(MaxNLocator(integer=True))

        NATURE_RC = {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
        }
        try:
            with plt.rc_context(NATURE_RC), PdfPages(filepath) as pdf:

                fig_title = plt.figure(figsize=FIG_SIZE)
                fig_title.patch.set_facecolor(R_BG)
                fig_title.text(
                    0.5, 0.62, "PathoLog.AI — MDRO Debug Report",
                    ha="center", va="center", fontsize=26,
                    fontweight="bold", color=R_TEXT)
                fig_title.text(
                    0.5, 0.52,
                    f"Generated: {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}",
                    ha="center", va="center", fontsize=13, color=R_TEXT2)
                date_str = max_date.strftime("%Y-%m-%d") if max_date else "Unknown"
                fig_title.text(
                    0.5, 0.38,
                    f"Aggregation: {self._selected_aggregation}   |   "
                    f"Lookback: {self._selected_lookback} days   |   "
                    f"Ward: {self._selected_ward}\n"
                    f"Data through: {date_str}   |   "
                    f"sklearn: {'Yes' if HAS_SKLEARN else 'No'}   |   "
                    f"XGBoost: {'Yes' if HAS_XGB else 'No'}   |   "
                    f"SHAP: {'Yes' if HAS_SHAP else 'No'}\n\n"
                    f"Pipeline: Direct colonization-adjusted incidence (β_t) prediction · Multi-step "
                    f"hurdle · Quantile regression · Lasso (L1) · "
                    f"Negative-binomial endemic-epidemic evaluation",
                    ha="center", va="center", fontsize=10,
                    color=R_MUTED, linespacing=1.8)
                organism_list = ", ".join(
                    d.display_name for d in MDRO_REGISTRY.values())
                fig_title.text(
                    0.5, 0.22, f"Organisms: {organism_list}",
                    ha="center", va="center", fontsize=10, color=R_MUTED)
                save_figure(fig_title, "00_title_page", pdf)
                plt.close(fig_title)

                self._render_attrition_flowchart(pdf, fig_dir, save_figure)

                for mdro_key, defn in MDRO_REGISTRY.items():
                    ind = indicators.get(mdro_key, {})
                    cls_m = ind.get("classification_metrics")
                    shap_text = shap_dict.get(mdro_key)

                    fig = plt.figure(figsize=FIG_SIZE)
                    fig.patch.set_facecolor(R_BG)
                    fig.suptitle(
                        f"{defn.icon_char}  {defn.display_name}  —  "
                        f"{defn.full_name}  (Page 1: Classification)",
                        fontsize=14, fontweight="bold", color=defn.color, y=0.97)

                    gs_p1 = gridspec.GridSpec(
                        2, 2, figure=fig, height_ratios=[1, 1.3],
                        hspace=0.35, wspace=0.30,
                        left=0.08, right=0.95, top=0.90, bottom=0.06)

                    ax_met = fig.add_subplot(gs_p1[0, 0])
                    ax_met.set_facecolor(R_BG2)
                    ax_met.axis("off")

                    if cls_m is not None and cls_m.is_valid:
                        lines = [
                            "Walk-Forward Classification Metrics",
                            "━" * 50, ""]

                        has_arrays = (
                            cls_m.val_y_true is not None
                            and cls_m.val_y_scores is not None
                            and len(np.unique(cls_m.val_y_true)) >= 2
                            and len(np.unique(cls_m.val_y_scores)) > 1)

                        header = f"  {'Metric':<14s} {'Value':>8s} {'95% CI':>18s} {'p-value':>10s}"
                        lines.append(header)
                        lines.append("  " + "─" * 52)

                        for label, val, mfn, null in [
                            ("AUROC", cls_m.auroc, roc_auc_score, 0.5),
                            ("AUPRC", cls_m.auprc, average_precision_score, 0.0),
                        ]:
                            if val is not None:
                                ci_str, p_str = "", ""
                                if has_arrays and HAS_SKLEARN:
                                    lo, hi, pv = self._bootstrap_metric_ci(
                                        cls_m.val_y_true, cls_m.val_y_scores,
                                        mfn, null_val=null)
                                    if lo is not None:
                                        ci_str = f"[{lo:.3f}, {hi:.3f}]"
                                        p_str = f"p={pv:.4f}" if pv is not None else ""
                                lines.append(
                                    f"  {label:<14s} {val:>8.4f} {ci_str:>18s} {p_str:>10s}")
                            else:
                                lines.append(f"  {label:<14s} {'N/A':>8s}")

                        for label, val in [
                            ("Sensitivity", cls_m.sensitivity),
                            ("Specificity", cls_m.specificity),
                            ("F1-Score", cls_m.f1),
                            ("PPV", cls_m.ppv),
                            ("NPV", cls_m.npv),
                        ]:
                            if val is not None:
                                lines.append(f"  {label:<14s} {val:>8.4f}")
                            else:
                                lines.append(f"  {label:<14s} {'N/A':>8s}")

                        lines.extend(["",
                                      f"  Validation periods : {cls_m.n_validation}",
                                      f"  Outbreak periods   : {cls_m.n_outbreaks}",
                                      f"  Non-outbreak       : {cls_m.n_non_outbreaks}"])
                        _cache_dbg = self.forecaster.ml_pipeline._wf_cache.get(mdro_key)
                        if _cache_dbg is not None and cls_m.val_time_indices:
                            try:
                                _d0 = _cache_dbg["feat_df"]["date"].iloc[cls_m.val_time_indices[0]]
                                _d1 = _cache_dbg["feat_df"]["date"].iloc[cls_m.val_time_indices[-1]]
                                lines.append(f"  Validation window   : {_d0.date()} to {_d1.date()}")
                            except Exception:
                                pass
                        if cls_m.calibrated_threshold is not None:
                            lines.append(
                                f"  Decision threshold : {cls_m.calibrated_threshold:.4f}")
                        lines.append(
                            f"  Outbreak threshold : {cls_m.outbreak_threshold:.1f} cases")

                        ax_met.text(
                            0.05, 0.95, "\n".join(lines),
                            transform=ax_met.transAxes, fontsize=8.5,
                            fontfamily="monospace", color=R_TEXT,
                            va="top", ha="left")
                    else:
                        reason = "Insufficient data"
                        if ind.get("is_sparse", False):
                            reason = "Series too sparse"
                        elif len(ind.get("raw", [])) < self.config.ML_MIN_DATA_POINTS:
                            reason = (f"Only {len(ind.get('raw', []))} points "
                                      f"(need ≥{self.config.ML_MIN_DATA_POINTS})")
                        ax_met.text(
                            0.5, 0.5,
                            f"Classification unavailable\n\n{reason}",
                            transform=ax_met.transAxes, fontsize=11,
                            color=R_MUTED, ha="center", va="center")

                    ax_info = fig.add_subplot(gs_p1[0, 1])
                    report_style_ax(ax_info, "Top Predictors (mean |SHAP|)", integer_y=False)

                    feat_imp = ind.get("feature_importance")
                    if feat_imp is not None and not feat_imp.empty:
                        top = feat_imp.head(8).iloc[::-1]
                        y_pos = np.arange(len(top))

                        display_names = [str(fname).strip() for fname in top["feature"]]

                        bar_colors = []
                        for fname in display_names:
                            if fname.startswith("lag_"):
                                bar_colors.append("#38bdf8")  # Autoregressive
                            elif fname.startswith("roll_"):
                                bar_colors.append("#22c55e")  # Rolling statistic
                            elif fname.startswith("diff_") or fname in ["cp_change", "ratio_short_long"]:
                                bar_colors.append("#f59e0b")  # Momentum
                            elif fname.endswith("_sin") or fname.endswith("_cos"):
                                bar_colors.append("#ec4899")  # Calendar harmonic
                            else:
                                bar_colors.append("#94a3b8")  # Fallback / Other

                        ax_info.barh(y_pos, top["importance"].values, color=bar_colors, alpha=0.85, height=0.6,
                                     zorder=3)
                        ax_info.set_yticks(y_pos)
                        ax_info.set_yticklabels(display_names, fontsize=8, color=R_TEXT2)
                        ax_info.set_xlabel("Mean |SHAP| value", fontsize=8, color=R_TEXT2)

                        # Add CV scores as text in the bottom right of this subplot
                        cv = ind.get("ml_cv_scores", {})
                        if cv and cv.get("mae") is not None:
                            ax_info.text(0.95, 0.05, f"CV MAE: {cv.get('mae'):.3f}",
                                         transform=ax_info.transAxes, fontsize=8, color=R_MUTED,
                                         ha="right", va="bottom", fontweight="bold")
                    else:
                        ax_info.text(0.5, 0.5, "Feature importance unavailable",
                                     transform=ax_info.transAxes, fontsize=11,
                                     color=R_MUTED, ha="center", va="center")

                    ee_eval = (ml_results.get("ee_evaluation", {}) if ml_results else {}).get(mdro_key)
                    naive_m = naive_dict.get(mdro_key)

                    def get_curve_data(m, is_ee=False):
                        if not HAS_SKLEARN or m is None or not getattr(m, 'is_valid', False):
                            return None, None, None, None
                        if is_ee:
                            y_true = getattr(m, 'val_outbreak_true', None)
                            y_scores = getattr(m, 'val_outbreak_prob', None)
                            auc = getattr(m, 'auroc_ee', None)
                            prc = getattr(m, 'auprc_ee', None)
                        else:
                            y_true = getattr(m, 'val_y_true', None)
                            y_scores = getattr(m, 'val_y_scores', None)
                            auc = getattr(m, 'auroc', None)
                            prc = getattr(m, 'auprc', None)
                        if y_true is not None and y_scores is not None and len(np.unique(y_true)) == 2 and len(
                                np.unique(y_scores)) > 1:
                            return y_true, y_scores, auc, prc
                        return None, None, None, None

                    ml_true, ml_scores, ml_auc, ml_prc = get_curve_data(cls_m)
                    ee_true, ee_scores, ee_auc, ee_prc = get_curve_data(ee_eval, is_ee=True)
                    naive_true, naive_scores, naive_auc, naive_prc = get_curve_data(naive_m)
                    arima_m = arima_dict.get(mdro_key)
                    arima_true, arima_scores, arima_auc, arima_prc = get_curve_data(arima_m)

                    glm_m = glm_dict.get(mdro_key)
                    glm_true, glm_scores, glm_auc, glm_prc = get_curve_data(glm_m)

                    std_ee_m = standalone_ee_dict.get(mdro_key)
                    std_ee_true, std_ee_scores, std_ee_auc, std_ee_prc = get_curve_data(std_ee_m, is_ee=True)

                    has_curves = (ml_true is not None or ee_true is not None or naive_true is not None
                                  or arima_true is not None or glm_true is not None or std_ee_true is not None)

                    ax_roc = fig.add_subplot(gs_p1[1, 0])
                    if has_curves:
                        ax_roc.plot([0, 1], [0, 1], color=R_MUTED, linewidth=1,
                                    linestyle="--", alpha=0.5, label="Random", zorder=2)

                        base_rgb = mcolors.to_rgb(defn.color)
                        light_color = tuple(c + (1 - c) * 0.45 for c in base_rgb)

                        if naive_true is not None:
                            fpr, tpr, _ = roc_curve(naive_true, naive_scores)
                            auc_label = f"Naive LOCF (AUC={naive_auc:.3f})" if naive_auc is not None else "Naive LOCF"
                            ax_roc.plot(fpr, tpr, color="#8c8c8c", linewidth=1.2, linestyle=":", label=auc_label,
                                        zorder=3)

                        if arima_true is not None:
                            fpr, tpr, _ = roc_curve(arima_true, arima_scores)
                            auc_label = f"ARIMA (AUC={arima_auc:.3f})" if arima_auc is not None else "ARIMA"
                            ax_roc.plot(fpr, tpr, color="#F39B7F", linewidth=1.2, linestyle="-.", label=auc_label,
                                        zorder=3)

                        if glm_true is not None:
                            fpr, tpr, _ = roc_curve(glm_true, glm_scores)
                            auc_label = f"GLM (AUC={glm_auc:.3f})" if glm_auc is not None else "GLM"
                            ax_roc.plot(fpr, tpr, color="#8491B4", linewidth=1.2, linestyle=":", label=auc_label,
                                        zorder=3)

                        if std_ee_true is not None:
                            fpr, tpr, _ = roc_curve(std_ee_true, std_ee_scores)
                            auc_label = f"Standalone EE (AUC={std_ee_auc:.3f})" if std_ee_auc is not None else "Standalone EE"
                            ax_roc.plot(fpr, tpr, color="#4DBBD5", linewidth=1.2, linestyle="-.", label=auc_label,
                                        zorder=3)

                        if ml_true is not None:
                            fpr, tpr, _ = roc_curve(ml_true, ml_scores)
                            auc_label = f"ML Only (AUC={ml_auc:.3f})" if ml_auc is not None else "ML Only"
                            ax_roc.plot(fpr, tpr, color=light_color, linewidth=2, linestyle="--", label=auc_label,
                                        zorder=4)

                        if ee_true is not None:
                            fpr, tpr, _ = roc_curve(ee_true, ee_scores)
                            auc_label = f"SOLVAR (AUC={ee_auc:.3f})" if ee_auc is not None else "SOLVAR"
                            ax_roc.plot(fpr, tpr, color=defn.color, linewidth=2.5, label=auc_label, zorder=5)
                            ax_roc.fill_between(fpr, tpr, alpha=0.15, color=defn.color, zorder=1)

                        ax_roc.set_xlabel("False Positive Rate", fontsize=9, color=R_TEXT2)
                        ax_roc.set_ylabel("True Positive Rate", fontsize=9, color=R_TEXT2)
                        ax_roc.set_xlim(-0.02, 1.02)
                        ax_roc.set_ylim(-0.02, 1.02)
                        ax_roc.legend(fontsize=6, loc="lower right",
                                      facecolor=R_CARD, edgecolor=R_GRID,
                                      labelcolor=R_TEXT2)
                        report_style_ax(ax_roc, "ROC Curve", integer_y=False)
                    else:
                        ax_roc.set_facecolor(R_BG2)
                        ax_roc.text(0.5, 0.5,
                                    "ROC curve unavailable\n(insufficient data or single class)",
                                    transform=ax_roc.transAxes, fontsize=11,
                                    color=R_MUTED, ha="center", va="center")
                        report_style_ax(ax_roc, "ROC Curve", integer_y=False)

                    ax_pr = fig.add_subplot(gs_p1[1, 1])
                    if has_curves:
                        from sklearn.metrics import precision_recall_curve as pr_curve

                        baseline = None
                        if ml_true is not None:
                            baseline = np.sum(ml_true) / len(ml_true)
                        elif ee_true is not None:
                            baseline = np.sum(ee_true) / len(ee_true)
                        elif naive_true is not None:
                            baseline = np.sum(naive_true) / len(naive_true)
                        elif std_ee_true is not None:
                            baseline = np.sum(std_ee_true) / len(std_ee_true)
                        elif arima_true is not None:
                            baseline = np.sum(arima_true) / len(arima_true)
                        elif glm_true is not None:
                            baseline = np.sum(glm_true) / len(glm_true)

                        if baseline is not None:
                            ax_pr.axhline(y=baseline, color=R_MUTED, linewidth=1,
                                          linestyle="--", alpha=0.5,
                                          label=f"Baseline = {baseline:.2f}", zorder=2)

                        # Create a lighter version of the organism's color for ML Only
                        base_rgb = mcolors.to_rgb(defn.color)
                        light_color = tuple(c + (1 - c) * 0.45 for c in base_rgb)

                        if naive_true is not None:
                            precision_vals, recall_vals, _ = pr_curve(naive_true, naive_scores)
                            pr_label = f"Naive LOCF (PRC={naive_prc:.3f})" if naive_prc is not None else "Naive LOCF"
                            ax_pr.plot(recall_vals, precision_vals, color="#8c8c8c", linewidth=1.2, linestyle=":",
                                       label=pr_label, zorder=3)

                        if arima_true is not None:
                            precision_vals, recall_vals, _ = pr_curve(arima_true, arima_scores)
                            pr_label = f"ARIMA (PRC={arima_prc:.3f})" if arima_prc is not None else "ARIMA"
                            ax_pr.plot(recall_vals, precision_vals, color="#F39B7F", linewidth=1.2, linestyle="-.",
                                       label=pr_label, zorder=3)

                        if glm_true is not None:
                            precision_vals, recall_vals, _ = pr_curve(glm_true, glm_scores)
                            pr_label = f"GLM (PRC={glm_prc:.3f})" if glm_prc is not None else "GLM"
                            ax_pr.plot(recall_vals, precision_vals, color="#8491B4", linewidth=1.2, linestyle=":",
                                       label=pr_label, zorder=3)

                        if std_ee_true is not None:
                            precision_vals, recall_vals, _ = pr_curve(std_ee_true, std_ee_scores)
                            pr_label = f"Standalone EE (PRC={std_ee_prc:.3f})" if std_ee_prc is not None else "Standalone EE"
                            ax_pr.plot(recall_vals, precision_vals, color="#4DBBD5", linewidth=1.2, linestyle="-.",
                                       label=pr_label, zorder=3)

                        if ml_true is not None:
                            precision_vals, recall_vals, _ = pr_curve(ml_true, ml_scores)
                            pr_label = f"ML Only (PRC={ml_prc:.3f})" if ml_prc is not None else "ML Only"
                            ax_pr.plot(recall_vals, precision_vals, color=light_color, linewidth=2, linestyle="--",
                                       label=pr_label, zorder=4)

                        if ee_true is not None:
                            precision_vals, recall_vals, _ = pr_curve(ee_true, ee_scores)
                            pr_label = f"SOLVAR (PRC={ee_prc:.3f})" if ee_prc is not None else "SOLVAR"
                            ax_pr.plot(recall_vals, precision_vals, color=defn.color, linewidth=2.5, label=pr_label,
                                       zorder=5)
                            ax_pr.fill_between(recall_vals, precision_vals, alpha=0.15, color=defn.color, zorder=1)

                        ax_pr.set_xlabel("Recall", fontsize=9, color=R_TEXT2)
                        ax_pr.set_ylabel("Precision", fontsize=9, color=R_TEXT2)
                        ax_pr.set_xlim(-0.02, 1.02)
                        ax_pr.set_ylim(-0.02, 1.05)
                        ax_pr.legend(fontsize=6, loc="upper right",
                                     facecolor=R_CARD, edgecolor=R_GRID,
                                     labelcolor=R_TEXT2)
                        report_style_ax(ax_pr, "Precision-Recall Curve", integer_y=False)
                    else:
                        ax_pr.set_facecolor(R_BG2)
                        ax_pr.text(0.5, 0.5,
                                   "PR curve unavailable\n(insufficient data or single class)",
                                   transform=ax_pr.transAxes, fontsize=11,
                                   color=R_MUTED, ha="center", va="center")
                        report_style_ax(ax_pr, "Precision-Recall Curve", integer_y=False)

                    save_figure(fig, f"{mdro_key}_p1_classification", pdf)
                    plt.close(fig)

                    fig2 = plt.figure(figsize=FIG_SIZE)
                    fig2.patch.set_facecolor(R_BG)
                    fig2.suptitle(
                        f"{defn.icon_char}  {defn.display_name}  —  "
                        f"{defn.full_name}  (Page 2: ML Diagnostics)",
                        fontsize=14, fontweight="bold", color=defn.color, y=0.97)

                    gs_p2 = gridspec.GridSpec(
                        2, 2, figure=fig2, height_ratios=[1.2, 1],
                        hspace=0.40, wspace=0.30,
                        left=0.08, right=0.95, top=0.90, bottom=0.06)

                    ax_ci = fig2.add_subplot(gs_p2[0, :])
                    q_fc = quantile_fc_dict.get(mdro_key)
                    ts_data = ts_dict.get(mdro_key)

                    if q_fc is not None and ts_data is not None and not ts_data.empty:
                        raw_data = ts_data["count"].values.astype(float)
                        hist_dates = pd.to_datetime(ts_data["date"].values)
                        fp = self.config.FORECAST_PERIODS
                        last_date = hist_dates[-1]
                        agg = self._selected_aggregation
                        if agg == "monthly":
                            fc_dates = pd.DatetimeIndex([
                                last_date + pd.DateOffset(months=i + 1) for i in range(fp)])
                        elif agg == "weekly":
                            fc_dates = pd.DatetimeIndex([
                                last_date + pd.Timedelta(weeks=i + 1) for i in range(fp)])
                        else:
                            fc_dates = pd.DatetimeIndex([
                                last_date + pd.Timedelta(days=i + 1) for i in range(fp)])

                        n_hist_show = min(len(raw_data), 60)
                        ax_ci.plot(hist_dates[-n_hist_show:], raw_data[-n_hist_show:],
                                   color=defn.color, linewidth=1.5, alpha=0.9,
                                   label="Observed", zorder=3)
                        ax_ci.fill_between(hist_dates[-n_hist_show:], 0,
                                           raw_data[-n_hist_show:],
                                           color=defn.color, alpha=0.10, zorder=1)

                        bridge_val = float(raw_data[-1])
                        q50 = q_fc.get("q50", np.zeros(fp))
                        q50_ext = np.concatenate([[bridge_val], q50])
                        d_ext = pd.DatetimeIndex([last_date]).append(fc_dates)
                        ax_ci.plot(d_ext, q50_ext, color="#3C5488", linewidth=1.5,
                                   label="ML median (q50)", zorder=5)

                        q10 = q_fc.get("q10", np.zeros(fp))
                        q90 = q_fc.get("q90", np.zeros(fp))
                        q10_ext = np.concatenate([[bridge_val], q10])
                        q90_ext = np.concatenate([[bridge_val], q90])
                        ax_ci.fill_between(d_ext, q10_ext, q90_ext,
                                           color="#3C5488", alpha=0.15,
                                           label="10th–90th percentile", zorder=2)

                        ax_ci.axvline(x=last_date, color=R_MUTED, linewidth=1,
                                      linestyle=":", alpha=0.5)
                        trans = blended_transform_factory(ax_ci.transData, ax_ci.transAxes)
                        ax_ci.text(fc_dates[0], 0.95, "FORECAST →", transform=trans,
                                   color=R_MUTED, fontsize=7, fontstyle="italic", va="top")

                        ax_ci.set_ylim(bottom=0)
                        ax_ci.legend(fontsize=8, loc="upper left",
                                     facecolor=R_CARD, edgecolor=R_GRID,
                                     labelcolor=R_TEXT2)
                        report_style_ax(ax_ci,
                            f"{defn.display_name} — ML Forecast with Quantile Confidence Bands")
                    else:
                        ax_ci.set_facecolor(R_BG2)
                        ax_ci.text(0.5, 0.5,
                                   "Quantile forecast unavailable",
                                   transform=ax_ci.transAxes, fontsize=11,
                                   color=R_MUTED, ha="center", va="center")
                        report_style_ax(ax_ci,
                            f"{defn.display_name} — ML Forecast with Quantile CI")

                    ax_corr = fig2.add_subplot(gs_p2[1, 0])
                    corr_mat = corr_dict.get(mdro_key)

                    if corr_mat is not None and not corr_mat.empty and corr_mat.shape[0] >= 2:
                        n_feat = corr_mat.shape[0]
                        cmap_corr = LinearSegmentedColormap.from_list(
                            "corr", [R_POS, R_BG2, R_NEG])
                        im = ax_corr.imshow(corr_mat.values, cmap=cmap_corr,
                                            vmin=-1, vmax=1, aspect="auto",
                                            interpolation="nearest")
                        full_names = [str(fn) for fn in corr_mat.columns]
                        ax_corr.set_xticks(range(n_feat))
                        ax_corr.set_xticklabels(full_names, rotation=45,
                                                ha="right", fontsize=6, color=R_TEXT2)
                        ax_corr.set_yticks(range(n_feat))
                        ax_corr.set_yticklabels(full_names, fontsize=6, color=R_TEXT2)
                        for i in range(n_feat):
                            for j in range(n_feat):
                                v = corr_mat.iloc[i, j]
                                color = R_BG if abs(v) > 0.5 else R_TEXT2
                                ax_corr.text(j, i, f"{v:.2f}", ha="center",
                                             va="center", fontsize=5, color=color)
                        fig2.colorbar(im, ax=ax_corr, fraction=0.046, pad=0.04)
                        max_offdiag = 0.0
                        for i in range(n_feat):
                            for j in range(n_feat):
                                if i != j:
                                    max_offdiag = max(max_offdiag,
                                                      abs(corr_mat.iloc[i, j]))
                        verdict = ("✓ No severe multicollinearity"
                                   if max_offdiag < 0.85
                                   else f"⚠ Max |r| = {max_offdiag:.2f}")
                        verdict_color = R_POS if max_offdiag < 0.85 else "#f59e0b"
                        ax_corr.set_xlabel(verdict, fontsize=8, color=verdict_color)
                        report_style_ax(ax_corr,
                        f"Feature Correlation (final retained set, n={n_feat})",
                            integer_y=False)
                    else:
                        ax_corr.set_facecolor(R_BG2)
                        ax_corr.text(0.5, 0.5,
                                     "Correlation matrix unavailable",
                                     transform=ax_corr.transAxes, fontsize=11,
                                     color=R_MUTED, ha="center", va="center")
                        report_style_ax(ax_corr, "Feature Correlation", integer_y=False)

                    ax_demo = fig2.add_subplot(gs_p2[1, 1])
                    ax_demo.set_facecolor(R_BG2)
                    ax_demo.axis("off")

                    bstats = beta_stats_dict.get(mdro_key)
                    if bstats is not None:
                        def _iqr_str(med, q1, q3, fmt=".2f"):
                            return f"{med:{fmt}} [{q1:{fmt}}–{q3:{fmt}}]"

                        ic_iqr = _iqr_str(
                            bstats.get('ic_median', 0),
                            bstats.get('ic_q1', 0),
                            bstats.get('ic_q3', 0))
                        cp_iqr = _iqr_str(
                            bstats.get('cp_median', 0),
                            bstats.get('cp_q1', 0),
                            bstats.get('cp_q3', 0))
                        bt_iqr = _iqr_str(
                            bstats.get('median', 0),
                            bstats.get('q1', 0),
                            bstats.get('q3', 0), fmt=".4f")

                        demo_lines = [
                            "Baseline Summary Statistics",
                            "━" * 58, "",
                            "  Variable              Mean    Median [IQR]           Zero%",
                            "  ───────────────────── ─────── ───────────────────── ─────",
                            f"  Incident cases       {bstats['ic_mean']:7.2f}  "
                            f"{ic_iqr:<22s}"
                            f"{bstats['ic_zero_frac'] * 100:5.1f}%",
                            f"  Colonization press.  {bstats['cp_mean']:7.2f}  "
                            f"{cp_iqr:<22s}"
                            f"  —",
                            f"  β_t (col.-adj. inc.) {bstats['mean']:7.4f}  "
                            f"{bt_iqr:<22s}"
                            f"{bstats['zero_frac'] * 100:5.1f}%",
                            "",
                            "  Derived indices",
                            "  ─────────────────────────────────────────",
                            f"  Overdispersion index (Var/Mean):  "
                            f"{bstats.get('overdispersion_index', 0):.2f}",
                            f"  IC Variance:                      "
                            f"{bstats['ic_variance']:.2f}",
                            f"  β_t Variance:                     "
                            f"{bstats['variance']:.4f}",
                            f"  Sample size (n):                  {bstats['n']}",
                            ""]
                        odi = bstats.get("overdispersion_index", 1.0)
                        zf = bstats["zero_frac"]
                        demo_lines.append("  Model justification")
                        demo_lines.append("  ─────────────────────────────────────────")
                        if zf > 0.30:
                            demo_lines.append(
                                f"  ✓ Hurdle model warranted: {zf * 100:.0f}% zero β_t")
                        else:
                            demo_lines.append(
                                f"  ○ Zero-inflation mild: {zf * 100:.0f}% zeros")
                        if odi > 1.5:
                            demo_lines.append(
                                f"  ✓ Tweedie/NB warranted: ODI = {odi:.2f} (>1.5)")
                        elif odi > 1.0:
                            demo_lines.append(
                                f"  ~ Mild overdispersion: ODI = {odi:.2f}")
                        else:
                            demo_lines.append(
                                f"  ○ Equi-/under-dispersed: ODI = {odi:.2f}")

                        ax_demo.text(
                            0.05, 0.95, "\n".join(demo_lines),
                            transform=ax_demo.transAxes, fontsize=8,
                            fontfamily="monospace", color=R_TEXT,
                            va="top", ha="left")
                    else:
                        ax_demo.text(0.5, 0.5,
                                     "Summary statistics unavailable",
                                     transform=ax_demo.transAxes, fontsize=11,
                                     color=R_MUTED, ha="center", va="center")

                    save_figure(fig2, f"{mdro_key}_p2_ml_diagnostics", pdf)
                    plt.close(fig2)

                    ee_eval_dict = ml_results.get("ee_evaluation", {}) if ml_results else {}
                    ee_eval = ee_eval_dict.get(mdro_key)

                    fig3 = plt.figure(figsize=FIG_SIZE)
                    fig3.patch.set_facecolor(R_BG)
                    fig3.suptitle(
                        f"{defn.icon_char}  {defn.display_name}  —  "
                        f"{defn.full_name}  (Page 3: Endemic-Epidemic Model Evaluation)",
                        fontsize=14, fontweight="bold", color=defn.color, y=0.97)

                    gs_p3 = gridspec.GridSpec(
                        2, 2, figure=fig3, height_ratios=[1, 1.2],
                        hspace=0.40, wspace=0.30,
                        left=0.08, right=0.95, top=0.90, bottom=0.06)

                    ax_ee_met = fig3.add_subplot(gs_p3[0, 0])
                    ax_ee_met.set_facecolor(R_BG2)
                    ax_ee_met.axis("off")

                    if ee_eval is not None and ee_eval.is_valid:
                        ee_lines = [
                            "Endemic-Epidemic Model Evaluation", "━" * 46, "",
                            "Continuous Metrics (EE case prediction)",
                                                                 "─" * 46]

                        if (ee_eval.val_actual_cases is not None
                                and ee_eval.val_predicted_cases is not None):
                            actual_a = ee_eval.val_actual_cases
                            pred_a = ee_eval.val_predicted_cases
                            if ee_eval.rmse is not None:
                                rmse_ci = ""
                                try:
                                    def rmse_fn(a, p):
                                        return float(np.sqrt(np.mean((a - p) ** 2)))

                                    rng_b = np.random.default_rng(42)
                                    boot_rmse = []
                                    for _ in range(2000):
                                        idx = rng_b.choice(len(actual_a), size=len(actual_a), replace=True)
                                        boot_rmse.append(rmse_fn(actual_a[idx], pred_a[idx]))
                                    lo_r = float(np.percentile(boot_rmse, 2.5))
                                    hi_r = float(np.percentile(boot_rmse, 97.5))
                                    rmse_ci = f"  95% CI: [{lo_r:.3f}, {hi_r:.3f}]"
                                except Exception:
                                    pass
                                ee_lines.append(f"  RMSE              {ee_eval.rmse:.4f}")
                                if rmse_ci:
                                    ee_lines.append(rmse_ci)
                            if ee_eval.mae is not None:
                                ee_lines.append(f"  MAE               {ee_eval.mae:.4f}")

                        ee_lines.extend(["",
                                         f"Probabilistic Classification (NegBin CDF)",
                                         "─" * 46,
                                         f"  Outbreak threshold  {ee_eval.outbreak_threshold:.1f} cases"])
                        if ee_eval.calibrated_threshold_ee is not None:
                            ee_lines.append(
                                f"  Decision P(outbreak) {ee_eval.calibrated_threshold_ee:.3f}")
                        for label, val in [
                            ("AUROC (EE)", ee_eval.auroc_ee),
                            ("AUPRC (EE)", ee_eval.auprc_ee),
                            ("F1-Score (EE)", ee_eval.f1_ee),
                            ("Sensitivity", ee_eval.sensitivity_ee),
                            ("Specificity", ee_eval.specificity_ee),
                            ("PPV", ee_eval.ppv_ee),
                            ("NPV", ee_eval.npv_ee),
                        ]:
                            ee_lines.append(
                                f"  {label:<22s} {val:.4f}" if val is not None
                                else f"  {label:<22s} N/A")

                        ee_lines.extend(["",
                                         f"  Validation periods : {ee_eval.n_validation}",
                                         f"  Outbreak periods   : {ee_eval.n_outbreaks}",
                                         f"  Non-outbreak       : {ee_eval.n_non_outbreaks}",
                                         f"  Mean λ (Epidemic)  : {ee_eval.lambda_used:.4f}",
                                         f"  Mean α (Dispersion): {ee_eval.alpha_used:.4f}"])

                        ax_ee_met.text(
                            0.05, 0.95, "\n".join(ee_lines),
                            transform=ax_ee_met.transAxes, fontsize=8,
                            fontfamily="monospace", color=R_TEXT,
                            va="top", ha="left")
                    else:
                        reason = ("Series too sparse for SOLVAR"
                                  if ind.get("is_sparse", False)
                                  else "Insufficient data for EE evaluation")
                        ax_ee_met.text(
                            0.5, 0.5,
                            f"EE evaluation unavailable\n\n{reason}",
                            transform=ax_ee_met.transAxes, fontsize=11,
                            color=R_MUTED, ha="center", va="center")

                    ax_compare = fig3.add_subplot(gs_p3[0, 1])
                    ax_compare.set_facecolor(R_BG2)
                    ax_compare.axis("off")

                    cls_m_cmp = ind.get("classification_metrics")
                    _cls_v = cls_m_cmp is not None and getattr(cls_m_cmp, 'is_valid', False)
                    _ee_v = ee_eval is not None and getattr(ee_eval, 'is_valid', False)
                    std_ee = standalone_ee_dict.get(mdro_key)
                    _std_ee_v = std_ee is not None and getattr(std_ee, 'is_valid', False)
                    naive_m = naive_dict.get(mdro_key)
                    _naive_v = naive_m is not None and getattr(naive_m, 'is_valid', False)
                    _arima_v = arima_m is not None and getattr(arima_m, 'is_valid', False)

                    cmp_lines = [
                        "ML vs Endemic-Epidemic vs Baselines Comparison",
                        "━" * 88, "",
                        f"  {'Metric':<12s} {'ML Only':>9s} {'SOLVAR':>9s} {'Std EE':>9s} {'ARIMA':>9s} {'Naive':>9s}",
                        f"  {'─' * 12} {'─' * 9} {'─' * 9} {'─' * 9} {'─' * 9} {'─' * 9}"]

                    def _fmt(val):
                        return f"{val:.4f}" if val is not None else "N/A"

                    for label, ml_val, ee_val, std_ee_val, arima_val, naive_val in [
                        ("AUROC",
                         cls_m_cmp.auroc if _cls_v else None,
                         ee_eval.auroc_ee if _ee_v else None,
                         std_ee.auroc_ee if _std_ee_v else None,
                         arima_m.auroc if _arima_v else None,
                         naive_m.auroc if _naive_v else None),
                        ("AUPRC",
                         cls_m_cmp.auprc if _cls_v else None,
                         ee_eval.auprc_ee if _ee_v else None,
                         std_ee.auprc_ee if _std_ee_v else None,
                         arima_m.auprc if _arima_v else None,
                         naive_m.auprc if _naive_v else None),
                        ("F1-Score",
                         cls_m_cmp.f1 if _cls_v else None,
                         ee_eval.f1_ee if _ee_v else None,
                         std_ee.f1_ee if _std_ee_v else None,
                         arima_m.f1 if _arima_v else None,
                         naive_m.f1 if _naive_v else None),
                        ("Sensitivity",
                         cls_m_cmp.sensitivity if _cls_v else None,
                         ee_eval.sensitivity_ee if _ee_v else None,
                         std_ee.sensitivity_ee if _std_ee_v else None,
                         arima_m.sensitivity if _arima_v else None,
                         naive_m.sensitivity if _naive_v else None),
                        ("Specificity",
                         cls_m_cmp.specificity if _cls_v else None,
                         ee_eval.specificity_ee if _ee_v else None,
                         std_ee.specificity_ee if _std_ee_v else None,
                         arima_m.specificity if _arima_v else None,
                         naive_m.specificity if _naive_v else None),
                        ("PPV",
                         cls_m_cmp.ppv if _cls_v else None,
                         ee_eval.ppv_ee if _ee_v else None,
                         std_ee.ppv_ee if _std_ee_v else None,
                         arima_m.ppv if _arima_v else None,
                         naive_m.ppv if _naive_v else None),
                        ("NPV",
                         cls_m_cmp.npv if _cls_v else None,
                         ee_eval.npv_ee if _ee_v else None,
                         std_ee.npv_ee if _std_ee_v else None,
                         arima_m.npv if _arima_v else None,
                         naive_m.npv if _naive_v else None),
                    ]:
                        cmp_lines.append(
                            f"  {label:<12s} {_fmt(ml_val):>9s} "
                            f"{_fmt(ee_val):>9s} {_fmt(std_ee_val):>9s} {_fmt(arima_val):>9s} {_fmt(naive_val):>9s}")

                    if _ee_v:
                        cmp_lines.extend(["", "EE Continuous Metrics", "─" * 62])
                        if ee_eval.rmse is not None:
                            cmp_lines.append(f"  {'RMSE':<14s} {ee_eval.rmse:.4f}")
                        if ee_eval.mae is not None:
                            cmp_lines.append(f"  {'MAE':<14s} {ee_eval.mae:.4f}")

                    cmp_lines.extend(["",
                                      "ML: direct binary outbreak-probability score.",
                                      "EE: Exact NegBin P(Outbreak) score.",
                                      "ARIMA: Standard AR(1) raw count score.",
                                      "Naive: LOCF (ŷ_t = y_{t−1}), raw count score."])

                    if _cls_v and _naive_v:
                        ml_auc = cls_m_cmp.auroc if cls_m_cmp.auroc is not None else 0
                        naive_auc = naive_m.auroc if naive_m.auroc is not None else 0
                        delta = ml_auc - naive_auc
                        if delta > 0.02:
                            cmp_lines.append(
                                f"\n✓ ML AUROC exceeds Naive by {delta:.3f}")
                        elif delta < -0.02:
                            cmp_lines.append(
                                f"\n⚠ Naive AUROC exceeds ML by {-delta:.3f}")
                        else:
                            cmp_lines.append(
                                f"\n~ ML and Naive AUROC within 0.02")

                    ax_compare.text(
                        0.05, 0.95, "\n".join(cmp_lines),
                        transform=ax_compare.transAxes, fontsize=7.5,
                        fontfamily="monospace", color=R_TEXT,
                        va="top", ha="left")

                    ax_ee_prob = fig3.add_subplot(gs_p3[1, 0])
                    if (ee_eval is not None and ee_eval.is_valid
                            and ee_eval.val_outbreak_prob is not None):
                        prob_x = np.arange(len(ee_eval.val_outbreak_prob))
                        prob_vals = ee_eval.val_outbreak_prob
                        ob_true = ee_eval.val_outbreak_true
                        dec_thr = ee_eval.calibrated_threshold_ee or 0.5

                        ax_ee_prob.axhline(y=dec_thr, color=R_NEG, linewidth=1.5,
                                           linestyle="--", alpha=0.7,
                                           label=f"Decision Thr = {dec_thr:.2f}", zorder=4)
                        ax_ee_prob.fill_between(prob_x, dec_thr, prob_vals,
                                                where=(prob_vals > dec_thr),
                                                color=R_NEG, alpha=0.12, zorder=2,
                                                interpolate=True)
                        ax_ee_prob.fill_between(prob_x, prob_vals, dec_thr,
                                                where=(prob_vals <= dec_thr),
                                                color=R_POS, alpha=0.08, zorder=2,
                                                interpolate=True)
                        ax_ee_prob.plot(prob_x, prob_vals, color=defn.color, linewidth=1.5,
                                        alpha=0.9, label="P(Outbreak)", zorder=3)

                        ob_mask = ob_true == 1
                        non_ob_mask = ob_true == 0
                        if np.any(ob_mask):
                            ax_ee_prob.scatter(prob_x[ob_mask], prob_vals[ob_mask],
                                               color=R_NEG, s=45, marker="^",
                                               edgecolors="white", linewidths=0.8,
                                               label=f"Outbreak ({int(np.sum(ob_mask))})",
                                               zorder=6)
                        if np.any(non_ob_mask):
                            ax_ee_prob.scatter(prob_x[non_ob_mask], prob_vals[non_ob_mask],
                                               color=R_POS, s=20, marker="o",
                                               edgecolors="white", linewidths=0.5,
                                               alpha=0.6,
                                               label=f"Non-outbreak ({int(np.sum(non_ob_mask))})",
                                               zorder=5)

                        ax_ee_prob.set_xlabel("Validation step", fontsize=8, color=R_TEXT2)
                        ax_ee_prob.set_ylabel("Probability", fontsize=8, color=R_TEXT2)
                        ax_ee_prob.set_ylim(0, 1.05)
                        ax_ee_prob.legend(fontsize=7, loc="upper right",
                                          facecolor=R_CARD, edgecolor=R_GRID,
                                          labelcolor=R_TEXT2)
                        report_style_ax(ax_ee_prob, "EE P(Outbreak) Time Series", integer_y=False)
                    else:
                        ax_ee_prob.set_facecolor(R_BG2)
                        ax_ee_prob.text(0.5, 0.5, "Probability time series unavailable",
                                        transform=ax_ee_prob.transAxes, fontsize=11,
                                        color=R_MUTED, ha="center", va="center")
                        report_style_ax(ax_ee_prob, "EE P(Outbreak) Time Series", integer_y=False)

                    ax_scatter = fig3.add_subplot(gs_p3[1, 1])
                    if (ee_eval is not None and ee_eval.is_valid
                            and ee_eval.val_actual_cases is not None):
                        actual = ee_eval.val_actual_cases
                        predicted = ee_eval.val_predicted_cases
                        ob_true_s = ee_eval.val_outbreak_true

                        max_val = max(float(np.max(actual)),
                                      float(np.max(predicted)), 1.0)
                        ax_scatter.plot([0, max_val * 1.1], [0, max_val * 1.1],
                                        color=R_MUTED, linewidth=1, linestyle="--",
                                        alpha=0.5, label="Perfect prediction", zorder=2)

                        ob_s = ob_true_s == 1
                        non_ob_s = ob_true_s == 0
                        if np.any(non_ob_s):
                            ax_scatter.scatter(actual[non_ob_s], predicted[non_ob_s],
                                               color=defn.color, s=30, alpha=0.7,
                                               edgecolors="white", linewidths=0.5,
                                               label="Non-outbreak", zorder=3)
                        if np.any(ob_s):
                            ax_scatter.scatter(actual[ob_s], predicted[ob_s],
                                               color=R_NEG, s=50, alpha=0.8, marker="D",
                                               edgecolors="white", linewidths=0.8,
                                               label="Outbreak period", zorder=4)

                        if len(actual) >= 3:
                            corr_val = np.corrcoef(actual, predicted)[0, 1]
                            ax_scatter.text(
                                0.05, 0.92, f"r = {corr_val:.3f}",
                                transform=ax_scatter.transAxes, fontsize=9,
                                fontweight="bold", color=R_TEXT,
                                bbox=dict(facecolor=R_CARD, alpha=0.85,
                                          edgecolor=R_GRID,
                                          boxstyle="round,pad=0.3"))

                        ax_scatter.set_xlabel("Actual cases", fontsize=9, color=R_TEXT2)
                        ax_scatter.set_ylabel("SOLVAR predicted cases", fontsize=9, color=R_TEXT2)
                        ax_scatter.set_xlim(left=0)
                        ax_scatter.set_ylim(bottom=0)
                        ax_scatter.legend(fontsize=7, loc="lower right",
                                          facecolor=R_CARD, edgecolor=R_GRID,
                                          labelcolor=R_TEXT2)
                        report_style_ax(ax_scatter, "SOLVAR: Predicted vs Actual Cases",
                                        integer_y=False)
                    else:
                        ax_scatter.set_facecolor(R_BG2)
                        ax_scatter.text(0.5, 0.5, "Scatter plot unavailable",
                                        transform=ax_scatter.transAxes, fontsize=11,
                                        color=R_MUTED, ha="center", va="center")
                        report_style_ax(ax_scatter, "SOLVAR: Predicted vs Actual Cases",
                                        integer_y=False)

                    save_figure(fig3, f"{mdro_key}_p3_ee_evaluation", pdf)
                    plt.close(fig3)

                    if getattr(self.config, "INCLUDE_MULTIHORIZON", True):
                        fig4 = plt.figure(figsize=FIG_SIZE)
                        fig4.patch.set_facecolor(R_BG)
                        fig4.suptitle(
                            f"{defn.icon_char}  {defn.display_name}  —  "
                            f"{defn.full_name}  (Page 4: Multi-Horizon Forecast Degradation)",
                            fontsize=14, fontweight="bold", color=defn.color, y=0.97)

                        gs_p4 = gridspec.GridSpec(1, 2, figure=fig4, wspace=0.30, left=0.08, right=0.95, top=0.85,
                                                  bottom=0.15)

                        ax_mh_roc = fig4.add_subplot(gs_p4[0, 0])
                        ax_mh_prc = fig4.add_subplot(gs_p4[0, 1])

                        ax_mh_roc.plot([0, 1], [0, 1], color=R_MUTED, linewidth=1, linestyle="--", alpha=0.5)

                        colors_mh = {"t+1": defn.color, "t+2": "#F39B7F", "t+3": "#DC0000"}

                        for step, (y_t, y_s) in [
                            ("t+1", (ee_eval.val_outbreak_true, ee_eval.val_outbreak_prob)),
                            ("t+2", (ee_eval.val_outbreak_true_t2, ee_eval.val_outbreak_prob_t2)),
                            ("t+3", (ee_eval.val_outbreak_true_t3, ee_eval.val_outbreak_prob_t3))
                        ]:
                            if y_t is not None and y_s is not None and len(np.unique(y_t)) == 2:
                                # ROC
                                fpr, tpr, _ = roc_curve(y_t, y_s)
                                auc_val = roc_auc_score(y_t, y_s)
                                ax_mh_roc.plot(fpr, tpr, color=colors_mh[step], linewidth=2,
                                               label=f"{step} (AUC={auc_val:.3f})")

                                # PRC
                                from sklearn.metrics import precision_recall_curve as pr_curve
                                precision_vals, recall_vals, _ = pr_curve(y_t, y_s)
                                prc_val = average_precision_score(y_t, y_s)
                                ax_mh_prc.plot(recall_vals, precision_vals, color=colors_mh[step], linewidth=2,
                                               label=f"{step} (PRC={prc_val:.3f})")

                        ax_mh_roc.set_xlabel("False Positive Rate", fontsize=9, color=R_TEXT2)
                        ax_mh_roc.set_ylabel("True Positive Rate", fontsize=9, color=R_TEXT2)
                        ax_mh_roc.legend(fontsize=8, loc="lower right", facecolor=R_CARD, edgecolor=R_GRID)
                        report_style_ax(ax_mh_roc, "Multi-Horizon ROC Curves (SOLVAR)", integer_y=False)

                        ax_mh_prc.set_xlabel("Recall", fontsize=9, color=R_TEXT2)
                        ax_mh_prc.set_ylabel("Precision", fontsize=9, color=R_TEXT2)
                        ax_mh_prc.legend(fontsize=8, loc="upper right", facecolor=R_CARD, edgecolor=R_GRID)
                        report_style_ax(ax_mh_prc, "Multi-Horizon PR Curves (SOLVAR)", integer_y=False)

                        save_figure(fig4, f"{mdro_key}_p4_multihorizon", pdf)
                        plt.close(fig4)

                mdro_cases_demo = self.forecaster.mdro_cases
                if mdro_cases_demo is not None and not mdro_cases_demo.empty:
                    incident_demo = mdro_cases_demo[mdro_cases_demo["is_incident"]].copy()

                    if not incident_demo.empty:
                        max_date_raw = incident_demo["date"].max().normalize()
                        dummy_ts = incident_demo.set_index("date").resample("W-MON").size().reset_index()
                        last_bin_date = dummy_ts["date"].iloc[-1].normalize()

                        if (last_bin_date - pd.Timedelta(days=6)) <= max_date_raw <= last_bin_date:
                            censor_cutoff = last_bin_date - pd.Timedelta(days=7)
                        else:
                            censor_cutoff = last_bin_date

                        lookback_cutoff = censor_cutoff - pd.Timedelta(days=self._selected_lookback)

                        incident_demo_pre = incident_demo[incident_demo["date"].dt.normalize() > lookback_cutoff].copy()

                        incident_demo = incident_demo[
                            (incident_demo["date"].dt.normalize() <= censor_cutoff) &
                            (incident_demo["date"].dt.normalize() > lookback_cutoff)
                            ].copy()
                    else:
                        incident_demo_pre = incident_demo.copy()

                    def _compute_demo_stats(subset_df, pre_censor_df=None):
                        n_episodes = len(subset_df)
                        n_pre_censor = len(pre_censor_df) if pre_censor_df is not None else n_episodes
                        n_censored = n_pre_censor - n_episodes

                        if "patient_key" in subset_df.columns and not subset_df["patient_key"].eq("").all():
                            patient_level_df = subset_df.drop_duplicates(subset=["patient_key"])
                        else:
                            patient_level_df = subset_df

                        n_unique = len(patient_level_df)

                        sex_counts = {}
                        if "sex" in patient_level_df.columns:
                            sex_up = patient_level_df["sex"].astype(str).str.strip().str.upper()
                            for s in ["M", "F"]:
                                c = int((sex_up == s).sum())
                                pct = c / max(n_unique, 1) * 100
                                sex_counts[s] = (c, pct)
                            other_c = n_unique - sum(v[0] for v in sex_counts.values())
                            if other_c > 0:
                                sex_counts["Other/Unk"] = (other_c,
                                                           other_c / max(n_unique, 1) * 100)

                        age_med, age_q1, age_q3 = None, None, None
                        if "age" in patient_level_df.columns:
                            ages = pd.to_numeric(patient_level_df["age"], errors="coerce").dropna()
                            if len(ages) > 0:
                                age_med = float(np.median(ages))
                                age_q1 = float(np.percentile(ages, 25))
                                age_q3 = float(np.percentile(ages, 75))

                        spec_top5 = []
                        if "specialty" in patient_level_df.columns:
                            sp = patient_level_df["specialty"].astype(str).str.strip()
                            sp = sp[sp.ne("") & sp.ne("nan") & sp.ne("None")]
                            if len(sp) > 0:
                                for name_sp, cnt in sp.value_counts().head(5).items():
                                    spec_top5.append((str(name_sp),
                                                      int(cnt), cnt / max(n_unique, 1) * 100))

                        return {
                            "n_episodes": n_episodes,
                            "n_pre_censor": n_pre_censor,
                            "n_censored": n_censored,
                            "n_unique": n_unique,
                            "sex": sex_counts,
                            "age_med": age_med, "age_q1": age_q1, "age_q3": age_q3,
                            "specialties": spec_top5,
                        }

                    all_demo = _compute_demo_stats(incident_demo, incident_demo_pre)
                    per_mdro_demo = {}
                    for mk_d in MDRO_REGISTRY:
                        sub = incident_demo[incident_demo["mdro_type"] == mk_d]
                        sub_pre = incident_demo_pre[incident_demo_pre["mdro_type"] == mk_d]
                        if not sub_pre.empty:
                            per_mdro_demo[mk_d] = _compute_demo_stats(sub, sub_pre)

                    fig_demo = plt.figure(figsize=FIG_SIZE)
                    fig_demo.patch.set_facecolor(R_BG)
                    fig_demo.suptitle(
                        "Table 1 — Patient Demographics (Incident Cases)",
                        fontsize=16, fontweight="bold", color=R_TEXT, y=0.97)

                    ax_t1 = fig_demo.add_subplot(111)
                    ax_t1.set_facecolor(R_BG2)
                    ax_t1.axis("off")

                    active_mdros = [
                        (mk_d, MDRO_REGISTRY[mk_d].display_name)
                        for mk_d in MDRO_REGISTRY if mk_d in per_mdro_demo
                    ]

                    cw = 16
                    lw = 22
                    tbl = []

                    hdr = f"  {'Characteristic':<{lw}s} {'Total':>{cw}s}"
                    for _, nm in active_mdros:
                        hdr += f" {nm:>{cw}s}"
                    tbl.append(hdr)
                    tbl.append("  " + "─" * (lw + (cw + 1) * (len(active_mdros) + 1)))

                    row = f"  {'N (incident episodes)':<{lw}s} {all_demo.get('n_pre_censor', all_demo['n_episodes']):>{cw},d}"
                    for mk_d, _ in active_mdros:
                        row += f" {per_mdro_demo[mk_d].get('n_pre_censor', per_mdro_demo[mk_d]['n_episodes']):>{cw},d}"
                    tbl.append(row)

                    row = f"  {'Right-censored removed':<{lw}s} {all_demo.get('n_censored', 0):>{cw},d}"
                    for mk_d, _ in active_mdros:
                        row += f" {per_mdro_demo[mk_d].get('n_censored', 0):>{cw},d}"
                    tbl.append(row)

                    row = f"  {'Final analyzed episodes':<{lw}s} {all_demo['n_episodes']:>{cw},d}"
                    for mk_d, _ in active_mdros:
                        row += f" {per_mdro_demo[mk_d]['n_episodes']:>{cw},d}"
                    tbl.append(row)

                    row = f"  {'N (unique patients)':<{lw}s} {all_demo['n_unique']:>{cw},d}"
                    for mk_d, _ in active_mdros:
                        row += f" {per_mdro_demo[mk_d]['n_unique']:>{cw},d}"
                    tbl.append(row)

                    tbl.append("")
                    tbl.append(f"  {'Sex, n (%)':<{lw}s}")
                    for sex_label in ["M", "F", "Other/Unk"]:
                        sc = all_demo["sex"].get(sex_label)
                        if sc is None:
                            continue
                        c_all, p_all = sc
                        cell_all = f"{c_all} ({p_all:.1f}%)"
                        row = f"    {sex_label:<{lw - 2}s} {cell_all:>{cw}s}"
                        for mk_d, _ in active_mdros:
                            sc2 = per_mdro_demo[mk_d]["sex"].get(sex_label)
                            if sc2:
                                c2, p2 = sc2
                                cell2 = f"{c2} ({p2:.1f}%)"
                            else:
                                cell2 = "0 (0.0%)"
                            row += f" {cell2:>{cw}s}"
                        tbl.append(row)

                    tbl.append("")
                    if all_demo["age_med"] is not None:
                        age_all = (f"{all_demo['age_med']:.0f} "
                                   f"[{all_demo['age_q1']:.0f}–"
                                   f"{all_demo['age_q3']:.0f}]")
                    else:
                        age_all = "N/A"
                    row = f"  {'Age, median [IQR]':<{lw}s} {age_all:>{cw}s}"
                    for mk_d, _ in active_mdros:
                        st = per_mdro_demo[mk_d]
                        if st["age_med"] is not None:
                            a_str = (f"{st['age_med']:.0f} "
                                     f"[{st['age_q1']:.0f}–"
                                     f"{st['age_q3']:.0f}]")
                        else:
                            a_str = "N/A"
                        row += f" {a_str:>{cw}s}"
                    tbl.append(row)

                    tbl.append("")
                    tbl.append(f"  {'Specialty, n (%)':<{lw}s}")
                    for rank in range(5):
                        if rank < len(all_demo["specialties"]):
                            sp_name, sp_cnt, sp_pct = all_demo["specialties"][rank]
                            sp_short = (sp_name[:14] + "…"
                                        if len(sp_name) > 15 else sp_name)
                            cell_all = f"{sp_cnt} ({sp_pct:.1f}%)"
                            row = f"    {sp_short:<{lw - 2}s} {cell_all:>{cw}s}"
                        else:
                            row = f"    {'—':<{lw - 2}s} {'—':>{cw}s}"

                        for mk_d, _ in active_mdros:
                            st = per_mdro_demo[mk_d]
                            if rank < len(st["specialties"]):
                                sp2_name, sp2_cnt, sp2_pct = st["specialties"][rank]
                                cell2 = f"{sp2_cnt} ({sp2_pct:.1f}%)"
                            else:
                                cell2 = "—"
                            row += f" {cell2:>{cw}s}"
                        tbl.append(row)

                    tbl.extend(["", "",
                                "Note: Counts are incident episodes after "
                                f"{MDROCaseIdentifier.DEDUP_WINDOW_DAYS}-day "
                                "deduplication (proxy for colonization pressure).",
                                "A patient may appear under multiple MDRO types. "
                                "Age and Specialty reflect values at time of isolate.",
                                "Excludes right-censored (incomplete) periods."])

                    max_line_len = max(len(l) for l in tbl) if tbl else 60
                    tbl_fontsize = 8 if max_line_len < 110 else 7 if max_line_len < 130 else 6

                    ax_t1.text(
                        0.02, 0.95, "\n".join(tbl),
                        transform=ax_t1.transAxes, fontsize=tbl_fontsize,
                        fontfamily="monospace", color=R_TEXT,
                        va="top", ha="left")

                    save_figure(fig_demo, "table1_demographics", pdf)
                    plt.close(fig_demo)

                    sensitivity_csv_rows: List[List[Any]] = []
                    if sensitivity_results:
                        sensitivity_csv_rows = self._render_sensitivity_pages(
                            pdf, save_figure, sensitivity_results)

                    txt_filepath = os.path.splitext(filepath)[0] + "_metrics.txt"
                    csv_filepath = os.path.splitext(filepath)[0] + "_table3.csv"
                    csv_rows: List[List[Any]] = [[
                        "Organism", "Model", "Horizon",
                        "AUROC", "AUROC_CI_lo", "AUROC_CI_hi",
                        "AUPRC", "AUPRC_CI_lo", "AUPRC_CI_hi",
                        "Sensitivity", "Sensitivity_CI_lo", "Sensitivity_CI_hi",
                        "Specificity", "Specificity_CI_lo", "Specificity_CI_hi",
                        "PPV", "PPV_CI_lo", "PPV_CI_hi",
                        "NPV", "NPV_CI_lo", "NPV_CI_hi",
                        "F1",
                    ]]

                    def make_metric_fn(metric_name, threshold):
                        def fn(y_t, y_s):
                            y_p = (y_s >= threshold).astype(int)
                            if metric_name == 'f1': return sklearn_f1_score(y_t, y_p, zero_division=0)
                            tn, fp, fn_val, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
                            if metric_name == 'sens': return tp / max(tp + fn_val, 1)
                            if metric_name == 'spec': return tn / max(tn + fp, 1)
                            if metric_name == 'ppv': return tp / max(tp + fp, 1)
                            if metric_name == 'npv': return tn / max(tn + fn_val, 1)
                            return 0.0

                        return fn

                    def get_all_cis(m, is_ee=False):
                        cis = {"auroc": "", "auprc": "", "f1": "", "sens": "", "spec": "", "ppv": "", "npv": ""}
                        if not m or not getattr(m, 'is_valid', False): return cis
                        y_t = m.val_outbreak_true if is_ee else m.val_y_true
                        y_s = m.val_outbreak_prob if is_ee else m.val_y_scores
                        thr = m.calibrated_threshold_ee if is_ee else m.calibrated_threshold
                        if thr is None: thr = 0.5
                        if y_t is not None and y_s is not None and HAS_SKLEARN:
                            lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, roc_auc_score)
                            if lo is not None: cis["auroc"] = f" (95% CI: {lo:.3f}-{hi:.3f})"
                            lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, average_precision_score, null_val=0.0)
                            if lo is not None: cis["auprc"] = f" (95% CI: {lo:.3f}-{hi:.3f})"
                            for key in ["f1", "sens", "spec", "ppv", "npv"]:
                                lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, make_metric_fn(key, thr), null_val=0.0)
                                if lo is not None: cis[key] = f" (95% CI: {lo:.3f}-{hi:.3f})"
                        return cis

                    with open(txt_filepath, "w", encoding="utf-8") as f:
                        f.write("=== SOLVAR EXTENSIVE METRICS LOG ===\n\n")
                        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(
                            f"Aggregation: {self._selected_aggregation} | Lookback: {self._selected_lookback} | Ward: {self._selected_ward}\n\n")

                        for mdro_key, defn in MDRO_REGISTRY.items():
                            f.write(f"=========================================\n")
                            f.write(f" {defn.display_name} ({mdro_key})\n")
                            f.write(f"=========================================\n")

                            bstats = beta_stats_dict.get(mdro_key, {})
                            if bstats:
                                f.write("[Baseline Statistics]\n")
                                for k, v in bstats.items():
                                    f.write(f"  {k}: {v}\n")
                                f.write("\n")

                            cls_m = indicators.get(mdro_key, {}).get("classification_metrics")

                            if cls_m and cls_m.is_valid and cls_m.n_validation > 0:
                                prevalence = (cls_m.n_outbreaks / cls_m.n_validation) * 100
                                f.write(f"[Outbreak Prevalence]\n")
                                f.write(
                                    f"  Overall Prevalence Rate: {prevalence:.1f}% ({cls_m.n_outbreaks}/{cls_m.n_validation} periods)\n\n")

                                if cls_m.feature_stability:
                                    f.write(f"[Feature Stability Across Folds]\n")
                                    top_stable = sorted(cls_m.feature_stability.items(), key=lambda x: x[1],
                                                        reverse=True)
                                    for feat, frac in top_stable:
                                        f.write(f"  {feat}: {frac * 100:.1f}%\n")
                                    f.write("\n")

                            feat_imp = indicators.get(mdro_key, {}).get("feature_importance")
                            if feat_imp is not None and not feat_imp.empty:
                                f.write(f"[SHAP Feature Importance]\n")
                                for _, row in feat_imp.iterrows():
                                    f.write(f"  {row['feature']}: {row['importance']:.4f}\n")
                                f.write("\n")

                            if cls_m and cls_m.is_valid:
                                f.write("[ML Only Baseline Info]\n")
                                f.write(f"  Outbreak Threshold (raw case count): {cls_m.outbreak_threshold}\n\n")

                            ee_eval = (ml_results.get("ee_evaluation", {}) if ml_results else {}).get(mdro_key)
                            if ee_eval and ee_eval.is_valid:
                                f.write("[SOLVAR EE Continuous Forecast & Model Parameters]\n")
                                f.write(
                                    f"  RMSE: {ee_eval.rmse}\n  MAE: {ee_eval.mae}\n  Pearson r: {ee_eval.pearson_r}\n")
                                f.write(
                                    f"  Lambda (Epidemic): {ee_eval.lambda_used}\n  Alpha (Dispersion): {ee_eval.alpha_used}\n\n")

                            def write_horizon_metrics(name, m, is_ee=False):
                                if not m or not getattr(m, 'is_valid', False): return

                                def _write_block(horizon_label, y_t, y_s, thr):
                                    if y_t is None or y_s is None or len(np.unique(y_t)) < 2: return
                                    try:
                                        auc = roc_auc_score(y_t, y_s)
                                        prc = average_precision_score(y_t, y_s)
                                        y_p = (y_s >= thr).astype(int)
                                        f1 = sklearn_f1_score(y_t, y_p, zero_division=0)
                                        tn, fp, fn_val, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
                                        sens = tp / max(tp + fn_val, 1)
                                        spec = tn / max(tn + fp, 1)
                                        ppv = tp / max(tp + fp, 1)
                                        npv = tn / max(tn + fn_val, 1)

                                        cis = {"auroc": "", "auprc": "", "f1": "", "sens": "", "spec": "", "ppv": "", "npv": ""}
                                        raw_ci = {"auroc": (None, None), "auprc": (None, None),
                                                 "f1": (None, None), "sens": (None, None),
                                                 "spec": (None, None), "ppv": (None, None),
                                                 "npv": (None, None)}
                                        if HAS_SKLEARN:
                                            lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, roc_auc_score)
                                            if lo is not None:
                                                cis["auroc"] = f" (95% CI: {lo:.3f}-{hi:.3f})"; raw_ci["auroc"] = (lo, hi)
                                            lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, average_precision_score, null_val=0.0)
                                            if lo is not None:
                                                cis["auprc"] = f" (95% CI: {lo:.3f}-{hi:.3f})"; raw_ci["auprc"] = (lo, hi)
                                            for key in ["f1", "sens", "spec", "ppv", "npv"]:
                                                lo, hi, _ = self._bootstrap_metric_ci(y_t, y_s, make_metric_fn(key, thr), null_val=0.0)
                                                if lo is not None:
                                                    cis[key] = f" (95% CI: {lo:.3f}-{hi:.3f})"; raw_ci[key] = (lo, hi)

                                        f.write(f"[{name} Metrics ({horizon_label})]\n")
                                        f.write(f"  AUROC: {auc:.4f}{cis['auroc']}\n  AUPRC: {prc:.4f}{cis['auprc']}\n  F1: {f1:.4f}{cis['f1']}\n")
                                        f.write(f"  Sensitivity: {sens:.4f}{cis['sens']}\n  Specificity: {spec:.4f}{cis['spec']}\n")
                                        f.write(f"  PPV: {ppv:.4f}{cis['ppv']}\n  NPV: {npv:.4f}{cis['npv']}\n\n")

                                        csv_rows.append([
                                            defn.display_name, name, horizon_label,
                                            f"{auc:.4f}", raw_ci["auroc"][0], raw_ci["auroc"][1],
                                            f"{prc:.4f}", raw_ci["auprc"][0], raw_ci["auprc"][1],
                                            f"{sens:.4f}", raw_ci["sens"][0], raw_ci["sens"][1],
                                            f"{spec:.4f}", raw_ci["spec"][0], raw_ci["spec"][1],
                                            f"{ppv:.4f}", raw_ci["ppv"][0], raw_ci["ppv"][1],
                                            f"{npv:.4f}", raw_ci["npv"][0], raw_ci["npv"][1],
                                            f"{f1:.4f}",
                                        ])
                                    except Exception:
                                        pass

                                thr = m.calibrated_threshold_ee if is_ee else m.calibrated_threshold
                                if thr is None: thr = 0.5

                                # t+1
                                y_t1 = m.val_outbreak_true if is_ee else m.val_y_true
                                y_s1 = m.val_outbreak_prob if is_ee else m.val_y_scores
                                _write_block("t+1", y_t1, y_s1, thr)

                                if getattr(self.config, "INCLUDE_MULTIHORIZON", True):
                                    # t+2
                                    y_t2 = m.val_outbreak_true_t2 if is_ee else m.val_y_true_t2
                                    y_s2 = m.val_outbreak_prob_t2 if is_ee else m.val_y_scores_t2
                                    _write_block("t+2", y_t2, y_s2, thr)

                                    # t+3
                                    y_t3 = m.val_outbreak_true_t3 if is_ee else m.val_y_true_t3
                                    y_s3 = m.val_outbreak_prob_t3 if is_ee else m.val_y_scores_t3
                                    _write_block("t+3", y_t3, y_s3, thr)

                            std_ee = standalone_ee_dict.get(mdro_key)
                            write_horizon_metrics("ML Only", cls_m, is_ee=False)
                            write_horizon_metrics("SOLVAR EE", ee_eval, is_ee=True)
                            write_horizon_metrics("Standalone EE", std_ee, is_ee=True)
                            write_horizon_metrics("ARIMA", arima_dict.get(mdro_key), is_ee=False)
                            write_horizon_metrics("GLM", glm_dict.get(mdro_key), is_ee=False)
                            write_horizon_metrics("Naive LOCF", naive_dict.get(mdro_key), is_ee=False)

                        self._write_sensitivity_text_log(f, sensitivity_results)

                sensitivity_csv_filepath = os.path.splitext(filepath)[0] + "_sensitivity.csv"
                if sensitivity_csv_rows:
                    import csv as _csv_mod_sens
                    with open(sensitivity_csv_filepath, "w", newline="", encoding="utf-8") as _sens_csv_f:
                        _csv_mod_sens.writer(_sens_csv_f).writerows(sensitivity_csv_rows)

                import csv as _csv_mod
                with open(csv_filepath, "w", newline="", encoding="utf-8") as _csv_f:
                    _csv_mod.writer(_csv_f).writerows(csv_rows)

                n_figures = len([f for f in os.listdir(fig_dir) if f.endswith('.png')])
                _sens_msg = (f"\nSensitivity CSV saved to:\n{sensitivity_csv_filepath}\n"
                             if sensitivity_csv_rows else "\n(No sensitivity analyses were enabled.)\n")
                self._show_message_dialog(
                    "Debug Report Saved",
                    f"Report saved to:\n{filepath}\n\n"
                    f"Metrics log saved to:\n{txt_filepath}\n\n"
                    f"Table 3-ready CSV saved to:\n{csv_filepath}\n"
                    f"{_sens_msg}\n"
                    f"Individual figures ({n_figures} PNG + SVG) saved to:\n"
                    f"{fig_dir}",
                    color="#22c55e")
                logger.info(
                    f"Debug report saved: {filepath} | Text log: {txt_filepath} | "
                    f"Table CSV: {csv_filepath} | + {n_figures} figures in {fig_dir}")

        except Exception as e:
            logger.error(f"Debug report generation failed: {e}", exc_info=True)
            self._show_message_dialog(
                "Report Generation Failed",
                f"An error occurred:\n\n{str(e)[:300]}",
                color="#ef4444")

    def refresh_dashboard(self, df=None):
        if self._is_loading:
            return

        if df is not None:
            self._last_df = df.copy()

        if self._last_df is None and self.data_manager is not None:
            try:
                loaded = self.data_manager.get_all_data()
                if loaded is not None and not loaded.empty:
                    self._last_df = loaded
                    logger.info(f"Loaded {len(loaded)} records from data_manager")
            except Exception as e:
                logger.error(f"data_manager load failed: {e}")

        work_df = df if df is not None else self._last_df
        if work_df is None or work_df.empty:
            logger.warning("No data to analyze.")
            for w in self._chart_frame.winfo_children():
                w.destroy()
            ctk.CTkLabel(self._chart_frame, text="No data available.\nUpload lab data first.",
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
        self._selected_lookback = lookback_map.get(self._lookback_combo.get(), 60)

        self._show_loading()

        thread = threading.Thread(target=self._run_pipeline_in_thread,
                                  args=(work_df.copy(),), daemon=True)
        thread.start()

    def destroy(self):
        self._close_old_figures()
        plt.close("all")
        super().destroy()


def launch_standalone(db_path=None):
    import sqlite3
    db = db_path or os.path.join(os.path.expanduser("~/Documents"), "hospital_data.db")
    df = pd.DataFrame()
    if os.path.exists(db):
        try:
            conn = sqlite3.connect(db)
            df = pd.read_sql("SELECT * FROM patient_records", conn)
            conn.close()
            logger.info(f"Loaded {len(df)} records from {db}")
        except Exception as e:
            logger.error(f"Could not read database: {e}")
    root = ctk.CTk()
    root.title("Solvar (Stochastic Outbreak Learning and Variance-Aware Regression) GUI v0.1.1 Public Beta Build 1041")
    root.geometry("1400x900")
    ctk.set_appearance_mode("dark")
    panel = MDRODashboardPanel(root)
    panel.pack(fill="both", expand=True)
    if not df.empty:
        panel._last_df = df
        logger.info("Data loaded into panel. Press 'Refresh Analysis' to run.")
    root.mainloop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
    launch_standalone()