"""Dummy functionality of Question3:Simultaneous Fit"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
from iminuit import Minuit
import matplotlib.pyplot as plt

from s1_sol.simple_estimates import plot_percentile_band,plot_std_band,bootstrap_curves


# =========================================================
# Global response models
# =========================================================

def mu_model(E0: np.ndarray, lambda_: float, delta: float) -> np.ndarray:
    """
    Mean response model for the measured energy.

    The mean reconstructed energy is assumed to depend linearly on the
    true energy E0:

        μ(E0) = λ E0 + Δ

    Parameters
    ----------
    E0 : ndarray
        True energies.
    lambda_ : float
        Linear response slope.
    delta : float
        Additive offset.

    Returns
    -------
    mu : ndarray
        Mean reconstructed energy for each E0.
    """
    return lambda_ * E0 + delta


def sigma_model_from_abc(E0: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    r"""
    Absolute energy resolution model.

    The width of the reconstructed energy distribution is parameterised as

    $$
    \sigma(E_0)
    = E_0 \sqrt{\frac{a^2}{E_0} + \frac{b^2}{E_0^2} + c^2}
    = \sqrt{a^2 E_0 + b^2 + c^2 E_0^2}.
    $$

    Parameters
    ----------
    E0 : ndarray
        True energies.
    a : float
        Stochastic term.
    b : float
        Noise term.
    c : float
        Constant term.

    Returns
    -------
    sigma : ndarray
        Absolute resolution σ(E0) for each E0.
    """
    E0 = np.asarray(E0, dtype=float)
    return np.sqrt(a * a * E0 + b * b + c * c * E0 * E0)


# =========================================================
# Simultaneous unbinned negative log-likelihood
# =========================================================

def nll_simultaneous_gaussian(
    lambda_: float,
    delta: float,
    a: float,
    b: float,
    c: float,
    E0: np.ndarray,
    E: np.ndarray,
) -> float:
    r"""
    Simultaneous unbinned negative log-likelihood for all events.

    For each event i, the measured energy E_i is assumed to follow

    $$
    E_i \sim \mathcal{N}\bigl(\mu(E_{0,i}),\, \sigma(E_{0,i})\bigr),
    $$

    where μ(E0) and σ(E0) are given by the global response models.
    Dropping additive constants independent of the parameters, the
    negative log-likelihood is

    $$
    -\ln\mathcal{L}
    = \sum_i \left[
        \ln \sigma(E_{0,i})
        + \frac{1}{2}
          \left(\frac{E_i - \mu(E_{0,i})}{\sigma(E_{0,i})}\right)^2
      \right].
    $$

    Parameters
    ----------
    lambda_, delta, a, b, c : float
        Global model parameters.
    E0 : ndarray
        True energies for all events.
    E : ndarray
        Measured energies for all events.

    Returns
    -------
    nll : float
        Value of the negative log-likelihood. Returns +∞ for
        unphysical parameter values (e.g. σ ≤ 0).
    """
    E0 = np.asarray(E0, dtype=float)
    E  = np.asarray(E,  dtype=float)

    sigma = sigma_model_from_abc(E0, a, b, c)
    if np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
        return float(np.inf)

    mu = mu_model(E0, lambda_, delta)
    z = (E - mu) / sigma
    return float(np.sum(np.log(sigma) + 0.5 * z * z))


# =========================================================
# Fit result container
# =========================================================

@dataclass(frozen=True)
class SimulFitResult:
    """
    Container for the result of the simultaneous unbinned MLE fit.
    """
    minuit: Minuit
    is_valid: bool
    has_accurate_covar: bool
    params: Dict[str, Tuple[float, float]]
    """
    Dictionary mapping parameter names to (value, uncertainty).
    """


# =========================================================
# Initial guess from Q2 trend fits
# =========================================================

def initial_guess_from_q2_trend_fits(
    mean_result_q2: dict,
    res_result_q2: dict,
) -> Tuple[float, float, float, float, float]:
    """
    Construct initial guesses for the simultaneous fit parameters
    using the Q2 trend-fit results.

    The best-fit parameters from the Q2 mean-response and resolution
    trend fits are used as starting values for the global simultaneous
    likelihood minimisation.

    Parameters
    ----------
    mean_result_q2 : dict
        Result dictionary from the Q2 mean trend fit. Must contain
        a ``"minuit"`` entry.
    res_result_q2 : dict
        Result dictionary from the Q2 resolution trend fit. Must contain
        a ``"minuit"`` entry.

    Returns
    -------
    lambda0, delta0, a0, b0, c0 : tuple of float
        Initial guesses for the simultaneous fit parameters.
    """
    m_mean = mean_result_q2["minuit"]
    m_res  = res_result_q2["minuit"]

    lambda0 = float(m_mean.values["lambda_"])
    delta0  = float(m_mean.values["delta"])

    a0 = max(float(m_res.values["a"]), 0.0)
    b0 = max(float(m_res.values["b"]), 0.0)
    c0 = max(float(m_res.values["c"]), 0.0)

    return lambda0, delta0, a0, b0, c0


# =========================================================
# Main simultaneous fit function
# =========================================================

def fit_simultaneous_unbinned(
    E0: np.ndarray,
    E: np.ndarray,
    *,
    mean_result_q2: Optional[dict] = None,
    res_result_q2: Optional[dict] = None,
    start: Optional[Dict[str, float]] = None,
) -> SimulFitResult:
    """
    Perform a simultaneous unbinned maximum-likelihood fit to all events.

    A single set of global parameters (λ, Δ, a, b, c) is fitted by
    maximising the joint likelihood of all measured energies E_i,
    conditional on their corresponding true energies E_{0,i}.

    Initial guesses are chosen according to the following priority:
      1. Explicit values provided via ``start``.
      2. Best-fit parameters from Q2 trend fits.
      3. Simple heuristic defaults.

    Parameters
    ----------
    E0 : ndarray
        True energies for all events.
    E : ndarray
        Measured energies for all events.
    mean_result_q2 : dict, optional
        Result dictionary from the Q2 mean trend fit.
    res_result_q2 : dict, optional
        Result dictionary from the Q2 resolution trend fit.
    start : dict, optional
        Explicit initial guesses for parameters.

    Returns
    -------
    SimulFitResult
        Object containing the Minuit instance, fit validity flags,
        and the best-fit parameters with uncertainties.
    """
    E0 = np.asarray(E0, dtype=float)
    E  = np.asarray(E,  dtype=float)
    if E0.shape != E.shape:
        raise ValueError(
            f"E0 and E must have same shape, got {E0.shape} vs {E.shape}."
        )

    # --- initial guesses ---
    if start is not None:
        lambda0 = float(start.get("lambda_", 1.0))
        delta0  = float(start.get("delta",  0.0))
        a0      = float(start.get("a",      0.1))
        b0      = float(start.get("b",      0.1))
        c0      = float(start.get("c",      0.01))

    elif (mean_result_q2 is not None) and (res_result_q2 is not None):
        lambda0, delta0, a0, b0, c0 = \
            initial_guess_from_q2_trend_fits(mean_result_q2, res_result_q2)

    else:
        lambda0, delta0 = 1.0, 0.0
        a0, b0, c0 = 0.1, 0.1, 0.01

    # --- Minuit setup ---
    def f(lambda_, delta, a, b, c):
        return nll_simultaneous_gaussian(lambda_, delta, a, b, c, E0, E)

    m = Minuit(
        f,
        lambda_=lambda0,
        delta=delta0,
        a=a0,
        b=b0,
        c=c0,
    )

    m.errordef = 0.5  # likelihood

    m.migrad()
    m.hesse()

    params = {
        "lambda_": (float(m.values["lambda_"]), float(m.errors["lambda_"])),
        "delta":   (float(m.values["delta"]),   float(m.errors["delta"])),
        "a":       (float(m.values["a"]),       float(m.errors["a"])),
        "b":       (float(m.values["b"]),       float(m.errors["b"])),
        "c":       (float(m.values["c"]),       float(m.errors["c"])),
    }

    return SimulFitResult(
        minuit=m,
        is_valid=bool(m.valid),
        has_accurate_covar=bool(m.accurate),
        params=params,
    )




def plot_figure_3_1(
    E0: np.ndarray,
    m_simul: Minuit,
    *,
    method: str = "std",
    n_boot: int = 2000,
    random_state: int | None = 42,
    n_grid: int = 300):
    r"""
    Make Figure 3.1 for Q3 (simultaneous unbinned likelihood fit).

    This figure shows the fitted *curves* (no per-$E_0$ datapoints are required here)
    for the global response model:

    - Mean response: $\mu_E(E_0) = \lambda E_0 + \delta$
    - Width: $\sigma_E(E_0) = \sqrt{a^2 E_0 + b^2 + c^2 E_0^2}$

    Following the plotting convention required by the coursework, we plot:

    - Left: $\mu_E(E_0) - E_0$
    - Right: $\sigma_E(E_0)/E_0$

    An uncertainty band is added by bootstrapping in *parameter space* using the
    fitted Minuit covariance (parametric bootstrap). The band type is controlled by
    ``method``:

    - ``method="std"``: $\pm 1\sigma$ using the pointwise standard deviation
    - ``method="percentile"``: central 68% interval using the 16th/84th percentiles

    Parameters
    ----------
    E0 : ndarray, shape (N,)
        True energies for all events (used only to define the plotting range).
    m_simul : Minuit
        Minuit object from the simultaneous unbinned fit. Must have a covariance
        matrix (i.e. ``m_simul.covariance`` not None).
        Parameter names are expected to be: ``lambda_``, ``delta``, ``a``, ``b``, ``c``.
    method : {"std", "percentile"}, optional
        Choice of uncertainty band definition. Default is "std".
    n_boot : int, optional
        Number of bootstrap parameter draws. Default is 2000.
    random_state : int or None, optional
        RNG seed for reproducibility. Default is 42.
    n_grid : int, optional
        Number of points on the smooth $E_0$ grid. Default is 300.
    savepath : str, optional
        Output path for the PDF figure. Default is "../figs/Figure3.1.pdf".

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : ndarray of matplotlib.axes.Axes
        The two axes, with ``ax[0]`` for $\mu_E - E_0$ and ``ax[1]`` for $\sigma_E/E_0$.

    Notes
    -----
    This function assumes the following helpers are already defined in your codebase:

    - ``bootstrap_curves(m, x, model, n_samples, random_state)``
    - ``plot_std_band(ax, x, y_central, y_boot, ...)``
    - ``plot_percentile_band(ax, x, y_central, y_boot, ...)``
    - ``mu_model(E0, lambda_, delta)``
    - ``sigma_model_from_abc(E0, a, b, c)``
    """
    # -------------------------
    # Validate / choose band fn
    # -------------------------
    if method == "std":
        band_fn = plot_std_band
        band_label = r"$\pm 1\sigma$"
        method_label = r"$\pm 1\sigma$ bootstrap band"
    elif method == "percentile":
        band_fn = plot_percentile_band
        band_label = r"16--84 percentile"
        method_label = r"percentile bootstrap band"

    else:
        raise ValueError("method must be 'std' or 'percentile'")

    E0 = np.asarray(E0, dtype=float)
    if E0.ndim != 1:
        raise ValueError("E0 must be a 1D array.")

    # -------------------------
    # Smooth grid in E0
    # -------------------------
    E0_fine = np.linspace(E0.min(), E0.max(), n_grid)

    # -------------------------
    # Models to feed bootstrap
    # IMPORTANT: signature must match Minuit parameter ordering
    # i.e. model(x, *m.values)
    # -------------------------
    def model_mu_minus_E0(E0_grid, lambda_, delta, a, b, c):
        return mu_model(E0_grid, lambda_, delta) - E0_grid

    def model_sigma_over_E0(E0_grid, lambda_, delta, a, b, c):
        return sigma_model_from_abc(E0_grid, a, b, c) / E0_grid

    # -------------------------
    # Bootstrap curves
    # -------------------------
    y_mu_c, y_mu_boot = bootstrap_curves(
        m_simul, E0_fine, model_mu_minus_E0, n_samples=n_boot, random_state=random_state
    )
    y_sig_c, y_sig_boot = bootstrap_curves(
        m_simul, E0_fine, model_sigma_over_E0, n_samples=n_boot, random_state=random_state + 1 if random_state is not None else None
    )

    # -------------------------
    # Plot
    # -------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    band_fn(
        ax[0],
        E0_fine,
        y_mu_c,
        y_mu_boot,
        band_kwargs=dict(alpha=0.3, label=rf"Bootstrap band ({band_label})"),
        line_kwargs=dict(label="Simultaneous fit"),
    )
    ax[0].set_xlabel(r"$E_0$")
    ax[0].set_ylabel(r"$\mu_E(E_0) - E_0$")
    ax[0].set_title(rf"Mean bias vs $E_0$ using {method_label}")
    ax[0].legend()

    band_fn(
        ax[1],
        E0_fine,
        y_sig_c,
        y_sig_boot,
        band_kwargs=dict(alpha=0.3, label=rf"Bootstrap band ({band_label})"),
        line_kwargs=dict(label="Simultaneous fit"),
    )
    ax[1].set_xlabel(r"$E_0$")
    ax[1].set_ylabel(r"$\sigma_E(E_0) / E_0$")
    ax[1].set_title(rf"Fractional resolution vs $E_0$ using {method_label}")
    ax[1].legend()

    plt.tight_layout()
    return fig, ax

def plot_parameter_comparison(
    results: dict,
    param_names=None,
):
    """
    Plot parameter estimates with uncertainties for different estimation methods,
    using one subplot per parameter (small multiples).

    Parameters
    ----------
    results : dict
        Dictionary containing estimation results, with structure:
            results[method]["values"][param]
            results[method]["errors"][param]

    param_names : list of str, optional
        List of parameter names to plot. If None, inferred from results.

    """


    # Infer parameter names if not given
    if param_names is None:
        param_names = list(results[next(iter(results))]["values"].keys())

    methods = list(results.keys())
    n_params = len(param_names)
    n_methods = len(methods)

    fig, axes = plt.subplots(
        nrows=n_params,
        ncols=1,
        figsize=(6.4, 6.4),
        sharex=True,
    )

    if n_params == 1:
        axes = [axes]

    x = np.arange(n_methods)

    for i, p in enumerate(param_names):
        ax = axes[i]

        y = np.array([results[m]["values"][p] for m in methods], dtype=float)
        ye = np.array([results[m]["errors"][p] for m in methods], dtype=float)

        ax.errorbar(
            x, y, yerr=ye,
            fmt="o", capsize=3, elinewidth=1
        )

        # Parameter label inside subplot
        ax.text(0.02, 0.85, p, transform=ax.transAxes)

        # Auto y-limits with padding
        ymin = np.min(y - ye)
        ymax = np.max(y + ye)
        pad = 0.2 * (ymax - ymin) if ymax > ymin else 1.0
        ax.set_ylim(ymin - pad, ymax + pad)

        ax.grid(True, alpha=0.3)

    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(methods, rotation=20, ha="right")
    axes[-1].set_xlabel("estimation type")

    fig.supylabel("estimate ± 1σ")
    fig.tight_layout()

