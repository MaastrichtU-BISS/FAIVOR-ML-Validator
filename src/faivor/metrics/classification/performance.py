from sklearn import metrics as skm
import numpy as np
from scipy.special import xlogy, xlog1py
import io, base64
import seaborn as sns
import matplotlib.pyplot as plt


def error_rate(y_true, y_pred):
    """Calculates custom error rate for classification."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return 1 - skm.accuracy_score(y_true, y_pred)

def negative_predictive_value(y_true, y_pred) -> float:
    """
    Calculates negative predictive value.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        The true target values.
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float
        The negative predictive value.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp=skm.confusion_matrix(y_true,y_pred).ravel()
    return tn/(tn+fn) if tn + fn else 0.0

def positive_predictive_value(y_true, y_pred) -> float:
    """
    Calculates positive predictive value for classification.
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        The true target values.
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float
        The positive predictive value.
        """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp=skm.confusion_matrix(y_true,y_pred).ravel()
    return tp/(tp+fp) if tp + fp else 0.0

def specificity(y_true, y_pred) -> float:
    """
    Calculates specificity for classification.
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        The true target values.
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float
        The specificity.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return skm.recall_score(y_true,y_pred,pos_label=0)

def sensitivity(y_true, y_pred) -> float:
    """
    Calculates sensitivity for classification.
    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        The true target values.
    y_pred : array-like of shape (n_samples,)

    Returns
    -------
    float
        The sensitivity.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return skm.recall_score(y_true,y_pred)


def log_likelihood(y_true, y_pred) -> float:
    """
    Calculate total Bernoulli log-likelihood.

    Parameters
    ----------
    y_true : array-like
        Observed binary outcomes (0 or 1).
    y_pred : array-like
        Predicted probabilities of outcome 1, within [0, 1].

    Returns
    -------
    float
        Total log-likelihood. Returns -inf if an observed outcome
        is assigned probability zero.
    """
    y = np.atleast_1d(np.asarray(y_true, dtype=float))
    p = np.atleast_1d(np.asarray(y_pred, dtype=float))

    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape or y.size == 0:
        raise ValueError("Inputs must be non-empty, matching 1-D arrays.")

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("y_true must contain only 0 and 1.")

    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("y_pred must contain finite probabilities in [0, 1].")

    return float(np.sum(xlogy(y, p) + xlog1py(1 - y, -p)))

def _log_likelihood_components(y_true, y_pred):
    """Return model log-likelihood, null log-likelihood, and sample size."""
    ll_model = log_likelihood(y_true, y_pred)

    y = np.asarray(y_true, dtype=float)
    event_rate = float(y.mean())

    if event_rate == 0 or event_rate == 1:
        raise ValueError(
            "Both outcome classes must be present to calculate "
            "these pseudo-R² measures."
        )

    null_predictions = np.full(y.shape, event_rate)
    ll_null = log_likelihood(y, null_predictions)

    return ll_model, ll_null, y.size

def mcfadden_r_squared(y_true, y_pred) -> float:
    """Calculate McFadden's pseudo-R²."""
    ll_model, ll_null, _ = _log_likelihood_components(y_true, y_pred)

    return float(1.0 - ll_model / ll_null)

def cox_snell_r_squared(y_true, y_pred) -> float:
    """Calculate Cox-Snell's pseudo-R²."""
    ll_model, ll_null, n = _log_likelihood_components(y_true, y_pred)

    with np.errstate(over="ignore"):
        result = -np.expm1(2.0 * (ll_null - ll_model) / n)

    return float(result)

def nagelkerke_r_squared(y_true, y_pred) -> float:
    """Calculate Nagelkerke's pseudo-R²."""
    ll_model, ll_null, n = _log_likelihood_components(y_true, y_pred)

    with np.errstate(over="ignore"):
        cox_snell = -np.expm1(2.0 * (ll_null - ll_model) / n)

    max_cox_snell = -np.expm1(2.0 * ll_null / n)

    return float(cox_snell / max_cox_snell)

def pic_violin_plot(y_true, y_pred):
    """Violin plot of predicted probabilities per outcome class, as a base64 PNG."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_pred.ndim == 2:
        # use the positive-class probability
        y_pred = y_pred[:, 1]

    fig, ax = plt.subplots()
    try:
        sns.violinplot(x=y_true, y=y_pred, fill=False, ax=ax)
        ax.set_xlabel("Observed outcome")
        ax.set_ylabel("Predicted probability")

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return base64.b64encode(buf.getvalue()).decode("utf-8")