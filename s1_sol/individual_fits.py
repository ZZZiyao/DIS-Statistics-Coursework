"""Dummy functionality of Question2:Inidividual Fits"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from iminuit import Minuit
from matplotlib.lines import Line2D


from s1_sol.simple_estimates import fit_mean,fit_resolution

# =========================================================
# Core: unbinned Normal NLL
# =========================================================

def nll_normal_unbinned(mu: float, sigma: float, x: np.ndarray) -> float:
    r"""
    Unbinned negative log-likelihood for Normal(mu, sigma) given samples x.

    Dropping constants independent of (mu, sigma):

    $$
    \mathrm{NLL}(\mu,\sigma)
    = \sum_j \left[
        \log\sigma
        + \frac{1}{2}\left(\frac{x_j-\mu}{\sigma}\right)^2
      \right]
    $$
    """
    if sigma <= 0:
        return np.inf
    x = np.asarray(x, dtype=float)
    z = (x - mu) / sigma
    return float(np.sum(np.log(sigma) + 0.5 * z * z))


# =========================================================
# Result container
# =========================================================

@dataclass(frozen=True)
class NormalFitResult:
    """Container for a single unbinned Normal MLE fit."""
    mu_hat: float
    sigma_hat: float
    mu_err: float
    sigma_err: float
    minuit: Minuit
    is_valid: bool
    has_accurate_covar: bool


# =========================================================
# Fit one group
# =========================================================

def fit_normal_unbinned(x: np.ndarray) -> NormalFitResult:
    """
    Fit Normal(mu, sigma) to 1D samples x by unbinned MLE (Minuit).

    Initial guesses:
        mu0    = mean(x)
        sigma0 = std(x) with ddof=0  (MLE convention)

    IMPORTANT: for likelihood fits, use errordef = 0.5.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("x must be a 1D array.")

    mu0 = float(np.mean(x))
    sigma0 = float(np.std(x, ddof=0))
    if (not np.isfinite(sigma0)) or (sigma0 <= 0):
        sigma0 = 1e-6

    m = Minuit(lambda mu, sigma: nll_normal_unbinned(mu, sigma, x),
               mu=mu0, sigma=sigma0)

    m.limits["sigma"] = (1e-12, None)
    m.errordef = 0.5

    m.migrad()
    m.hesse()

    return NormalFitResult(
        mu_hat=float(m.values["mu"]),
        sigma_hat=float(m.values["sigma"]),
        mu_err=float(m.errors["mu"]),
        sigma_err=float(m.errors["sigma"]),
        minuit=m,
        is_valid=bool(m.valid),
        has_accurate_covar=bool(m.accurate),
    )


# =========================================================
# Grouped fits: task-required version (fit E at fixed E0)
# =========================================================

def fit_individual_normals_of_E_by_E0(
    E0: np.ndarray,
    E: np.ndarray,
) -> Tuple[np.ndarray, Dict[float, NormalFitResult]]:
    """
    For each fixed E0, fit the distribution of E with an unbinned Normal MLE:

        E | E0 ~ Normal(mu_indiv(E0), sigma_indiv(E0))
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have the same shape.")

    unique_E0 = np.unique(E0)
    results: Dict[float, NormalFitResult] = {}

    for e0 in unique_E0:
        mask = (E0 == e0)
        results[float(e0)] = fit_normal_unbinned(E[mask])

    return unique_E0, results


def fit_individual_normals_of_E_from_csv(
    path: str,
    load_csv_func: Callable[[str], Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, Dict[float, NormalFitResult]]:
    """Convenience wrapper loading (E0, E) from CSV."""
    E0, E = load_csv_func(path)
    return fit_individual_normals_of_E_by_E0(E0, E)


# =========================================================
# Plot utilities
# =========================================================

def _normal_pdf(x: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (1.0 / (np.sqrt(2 * np.pi) * sigma)) * np.exp(
        -0.5 * ((x - mu) / sigma) ** 2
    )


def _pick_E0_to_plot(
    fit_results: Dict[float, NormalFitResult],
    nrows: int,
    ncols: int,
    E0_vals: Optional[np.ndarray] = None,
) -> np.ndarray:
    nplots = nrows * ncols
    if E0_vals is not None:
        return np.asarray(E0_vals, dtype=float)[:nplots]
    keys = np.array(list(fit_results.keys()), dtype=float)
    keys.sort()
    return keys[:nplots]


# =========================================================
# Plot: fit E, visualise residuals r = E - E0
# =========================================================

def plot_individual_residual_fits(
    E0: np.ndarray,
    E: np.ndarray,
    fit_results_E: Dict[float, NormalFitResult],
    nrows: int = 2,
    ncols: int = 3,
    bins: int = 40,
    show_errors: bool = True,
    E0_vals: Optional[np.ndarray] = None,
):
    """
    Plot residual distributions r = E - E0 for several E0 groups,
    overlaying Normal curves derived from fits of E.

    If
        E ~ Normal(mu_E, sigma_E),
    then
        r = E - E0 ~ Normal(mu_E - E0, sigma_E).
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have the same shape.")

    E0_to_plot = _pick_E0_to_plot(fit_results_E, nrows, ncols, E0_vals)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.8 * ncols, 3.6 * nrows),
        sharex=False,
        sharey=False,
    )
    axes = np.asarray(axes).reshape(-1)

    for ax, e0 in zip(axes, E0_to_plot):
        mask = (E0 == e0)
        r = E[mask] - e0

        counts, edges, _ = ax.hist(
            r, bins=bins, histtype="step", linewidth=1.2, label="Data"
        )
        centers = 0.5 * (edges[:-1] + edges[1:])
        binw = edges[1] - edges[0]
        N = len(r)

        res = fit_results_E[float(e0)]
        mu_r = res.mu_hat - e0
        sigma_r = res.sigma_hat

        y_fit = _normal_pdf(centers, mu_r, sigma_r) * N * binw
        ax.plot(centers, y_fit, color="C1", label="Normal MLE fit")

        ax.set_title(fr"$E_0 = {e0:.1f}$")
        ax.set_xlabel(r"$E - E_0$")
        ax.set_ylabel("Counts")
        ax.legend(fontsize=8)

        if show_errors:
            txt = (
                rf"$\hat\mu_E = {res.mu_hat-e0:.3g}\pm{res.mu_err:.2g}$" "\n"
                rf"$\hat\sigma_E = {res.sigma_hat:.3g}\pm{res.sigma_err:.2g}$"
            )
        else:
            txt = (
                rf"$\hat\mu_E = {res.mu_hat-e0:.3g}$" "\n"
                rf"$\hat\sigma_E = {res.sigma_hat:.3g}$"
            )

        ax.text(
            0.05, 0.95, txt,
            transform=ax.transAxes,
            fontsize=9, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

    for ax in axes[len(E0_to_plot):]:
        ax.axis("off")

    plt.tight_layout()
    return fig, axes

def plot_individual_E_fits(
    E0: np.ndarray,
    E: np.ndarray,
    fit_results_E: Dict[float, NormalFitResult],
    nrows: int = 2,
    ncols: int = 3,
    bins: int = 40,
    show_errors: bool = True,
    E0_vals: Optional[np.ndarray] = None,
):
    """
    Plot the distributions of E for several fixed E0 groups, overlaying the
    corresponding unbinned Normal MLE fits.

    This visualises directly the fitted model:
        E | E0 ~ Normal(mu_E(E0), sigma_E(E0))
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have the same shape.")

    # which E0 values to plot
    E0_to_plot = _pick_E0_to_plot(fit_results_E, nrows, ncols, E0_vals)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.8 * ncols, 3.6 * nrows),
        sharex=False,
        sharey=False,
    )
    axes = np.asarray(axes).reshape(-1)

    for ax, e0 in zip(axes, E0_to_plot):
        mask = (E0 == e0)
        x = E[mask]   # <-- plot E itself

        # histogram of E
        counts, edges, _ = ax.hist(
            x,
            bins=bins,
            histtype="step",
            linewidth=1.2,
            label="Data",
        )

        centers = 0.5 * (edges[:-1] + edges[1:])
        binw = edges[1] - edges[0]
        N = len(x)

        # fitted parameters (fit was done on E)
        res = fit_results_E[float(e0)]
        mu_E = res.mu_hat
        sigma_E = res.sigma_hat

        # Normal PDF scaled to histogram counts
        y_fit = _normal_pdf(centers, mu_E, sigma_E) * N * binw

        ax.plot(
            centers,
            y_fit,
            color="C1",
            label="Normal MLE fit",
        )

        ax.set_title(fr"$E_0 = {e0:.1f}$")
        ax.set_xlabel(r"$E$")
        ax.set_ylabel("Counts")
        ax.legend(fontsize=8)

        # annotation
        if show_errors:
            txt = (
                rf"$\hat\mu_E = {mu_E:.3g}\pm{res.mu_err:.2g}$" "\n"
                rf"$\hat\sigma_E = {sigma_E:.3g}\pm{res.sigma_err:.2g}$"
            )
        else:
            txt = (
                rf"$\hat\mu_E = {mu_E:.3g}$" "\n"
                rf"$\hat\sigma_E = {sigma_E:.3g}$"
            )

        ax.text(
            0.05,
            0.95,
            txt,
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

    # hide unused panels
    for ax in axes[len(E0_to_plot):]:
        ax.axis("off")

    plt.tight_layout()
    return fig, axes

def plot_figure_2_1(
    E0: np.ndarray,
    E: np.ndarray,
    fit_results: dict,
    bins: int = 100,
):
    r"""
    Make Figure 2.1 as required in the coursework.

    Left panel:
      - Residual distributions r = E - E0 for each E0 overlaid (step histograms)
      - Corresponding Normal likelihood fits overlaid (solid curves)
      - Colour encodes E0; legend shows only E0 values

    Right panel:
      - Overall residual distribution r = E - E0 for all events (counts)
      - Appropriately normalised mixture (sum) of per-E0 fitted sub-distributions,
        converted to expected histogram counts:
            y_mix(r) = p_mix(r) * N_tot * bin_width

    Saved to ../figs/Figure2.1.pdf

    Returns
    -------
    fig, ax
        Matplotlib figure and axes array (shape (2,)).
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have the same shape.")

    # Use the keys of fit_results as the authoritative list of E0 values
    unique_E0 = np.array(sorted(fit_results.keys()), dtype=float)

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # ==================================================
    # Left panel: per-E0 residuals + fits (colour encodes E0)
    # ==================================================

    colors = plt.get_cmap("tab10").colors  # list of RGB tuples

    handles: list[Line2D] = []

    # --- key change: shared bin edges for all E0 groups ---
    r_all_left = E - E0
    edges_shared = np.histogram_bin_edges(r_all_left, bins=bins)

    for i, e0 in enumerate(unique_E0):
        mask = (E0 == e0)
        r = E[mask] - e0
        color = tuple(map(float, colors[i % 10]))  # 强制变成 python tuple (r,g,b)

        ax[0].hist(
            r,
            bins=edges_shared,
            density=False,
            histtype="bar",
            color=color,
            alpha=0.28,
            edgecolor="none",   # 先别画边框，避免 Matplotlib 对 edgecolor 挑刺
            linewidth=0.0,
)

        # Fit parameters come from the fit of E, shifted into residual space
        res = fit_results[float(e0)]
        mu_r = res.mu_hat - e0
        sigma = res.sigma_hat

        # Smooth grid for the curve (match shared histogram range)
        r_grid = np.linspace(edges_shared[0], edges_shared[-1], 400)

        # Convert density -> expected counts per bin
        N = len(r)
        binw = edges_shared[1] - edges_shared[0]
        y_fit = _normal_pdf(r_grid, mu_r, sigma) * N * binw

        ax[0].plot(
            r_grid,
            y_fit,
            lw=1.3,
            color=color,
            linestyle="-",
        )

        handles.append(Line2D([0], [0], color=color, lw=2, label=fr"$E_0={e0:.0f}$"))

    ax[0].set_xlabel(r"$E - E_0$")
    ax[0].set_ylabel("Counts")
    ax[0].set_title(r"Residual distributions per $E_0$")
    ax[0].legend(handles=handles, fontsize=8, ncol=2, frameon=False)



    # ==================================================
    # Right panel: overall residual + mixture model (counts)
    # ==================================================
    r_all = E - E0

    # Overall residual histogram (counts)
    _, edges_all, _ = ax[1].hist(
        r_all,
        bins=bins,
        density=False,
        histtype="step",
        linewidth=1.2,
        label="All data",
    )

    r_grid = np.linspace(edges_all[0], edges_all[-1], 800)
    p_mix = np.zeros_like(r_grid)

    N_tot = len(r_all)
    binw_all = edges_all[1] - edges_all[0]

    # Mixture density in residual space
    for e0 in unique_E0:
        mask = (E0 == e0)
        N_e0 = np.count_nonzero(mask)
        weight = N_e0 / N_tot

        res = fit_results[float(e0)]
        mu_r = res.mu_hat - e0
        sigma = res.sigma_hat

        p_mix += weight * _normal_pdf(r_grid, mu_r, sigma)

    # Convert density -> expected counts per bin
    y_mix = p_mix * N_tot * binw_all

    ax[1].plot(
        r_grid,
        y_mix,
        lw=1.5,
        label="Mixture of fitted sub-distributions",
    )

    ax[1].set_xlabel(r"$E - E_0$")
    ax[1].set_ylabel("Counts")
    ax[1].set_title(r"Overall residual and mixture model")
    ax[1].legend()

    plt.tight_layout()
    return fig, ax

def plot_individual_mle_stats(
    E0_vals: np.ndarray,
    indiv_results: dict,
):
    """
    Diagnostic 2x2 plot of individual unbinned MLE estimates.

    Panels:
      (1,1) mu_indiv(E0)
      (1,2) sigma_indiv(E0)
      (2,1) mu_indiv(E0) - E0
      (2,2) sigma_indiv(E0) / E0

    All points include Minuit (Hesse) uncertainties.
    No trend fits are shown.
    """

    E0_vals = np.asarray(E0_vals, dtype=float)

    mu = np.array([indiv_results[e0].mu_hat for e0 in E0_vals])
    mu_err = np.array([indiv_results[e0].mu_err for e0 in E0_vals])

    sigma = np.array([indiv_results[e0].sigma_hat for e0 in E0_vals])
    sigma_err = np.array([indiv_results[e0].sigma_err for e0 in E0_vals])

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.6))

    # --------------------------------------------------
    # (1,1) mu_indiv vs E0
    # --------------------------------------------------
    ax = axes[0, 0]
    ax.errorbar(
        E0_vals, mu, yerr=mu_err,
        fmt="o", capsize=3
    )
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\mu_{\mathrm{indiv}}$")
    ax.set_title(r"Individual MLE mean")

    # --------------------------------------------------
    # (1,2) sigma_indiv vs E0
    # --------------------------------------------------
    ax = axes[0, 1]
    ax.errorbar(
        E0_vals, sigma, yerr=sigma_err,
        fmt="o", capsize=3
    )
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\sigma_{\mathrm{indiv}}$")
    ax.set_title(r"Individual MLE width")

    # --------------------------------------------------
    # (2,1) mean bias: mu_indiv - E0
    # --------------------------------------------------
    ax = axes[1, 0]
    ax.errorbar(
        E0_vals,
        mu - E0_vals,
        yerr=mu_err,
        fmt="o", capsize=3
    )
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\mu_{\mathrm{indiv}} - E_0$")
    ax.set_title(r"Mean bias")

    # --------------------------------------------------
    # (2,2) fractional resolution: sigma_indiv / E0
    # --------------------------------------------------
    ax = axes[1, 1]
    ax.errorbar(
        E0_vals,
        sigma / E0_vals,
        yerr=sigma_err / E0_vals,
        fmt="o", capsize=3
    )
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\sigma_{\mathrm{indiv}} / E_0$")
    ax.set_title(r"Fractional resolution")

    plt.tight_layout()
    return fig, axes


def fit_trends_from_individual_fits(
    E0_vals: np.ndarray,
    indiv_results: dict,
):
    """
    Perform the trend fits required in Q2(ii) using individual (unbinned)
    Normal fits at each E0.

    This function:
      - extracts mu_indiv(E0) and sigma_indiv(E0) with their uncertainties,
      - performs least-squares fits for
            * mean response: lambda, Delta
            * resolution: a, b, c

    No plotting is done here.
    """

    # --------------------------------------------------
    # Extract arrays from individual fits
    # --------------------------------------------------
    E0_vals = np.asarray(E0_vals, dtype=float)

    mu_indiv = np.array([indiv_results[e0].mu_hat for e0 in E0_vals])
    mu_err   = np.array([indiv_results[e0].mu_err for e0 in E0_vals])

    sigma_indiv = np.array([indiv_results[e0].sigma_hat for e0 in E0_vals])
    sigma_err   = np.array([indiv_results[e0].sigma_err for e0 in E0_vals])

    # --------------------------------------------------
    # Trend fits (reuse existing code)
    # --------------------------------------------------
    mean_result = fit_mean(E0_vals, mu_indiv, mu_err)
    res_result  = fit_resolution(E0_vals, sigma_indiv, sigma_err)

    return mean_result, res_result
