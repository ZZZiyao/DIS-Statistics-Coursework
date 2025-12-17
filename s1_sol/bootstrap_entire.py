"""Dummy functionality of Question4:Bootstrap Entire Sample"""

from __future__ import annotations
from typing import Dict, Tuple, Optional,Sequence
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd




# ----------------------------
# Q1 imports
# ----------------------------
from s1_sol.simple_estimates import (
    group_by_E0,
    compute_sample_stats,
    fit_mean,
    fit_resolution,
)

# ----------------------------
# Q2 imports
# ----------------------------
from s1_sol.individual_fits import (
    fit_individual_normals_of_E_by_E0,
    fit_trends_from_individual_fits,
)



# ----------------------------
# Q3 imports
# ----------------------------
from s1_sol.simultaneous_fit import fit_simultaneous_unbinned

# =========================================================
# Bootstrap indices
# =========================================================

def make_bootstrap_indices(
    n_events: int,
    B: int = 2500,
    seed: Optional[int] = 42,
    dtype=np.int32,
) -> np.ndarray:
    """
    Generate non-parametric bootstrap indices.

    Each bootstrap replicate is a length-n_events index array sampled
    with replacement from [0, n_events).

    Returns
    -------
    idx : ndarray, shape (B, n_events)
        idx[b] contains indices for bootstrap replicate b.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_events, size=(B, n_events), dtype=dtype)


# =========================================================
# Common: pretty printing (same for Q1 and Q2)
# =========================================================

def print_bootstrap_summary(tag: str, summary: Dict[str, int]) -> None:
    print(f"\n=== {tag} bootstrap summary ===")
    for k, v in summary.items():
        print(f"{k:>26s}: {v}")


def print_reps_sizes(tag: str, reps: Dict[str, np.ndarray]) -> None:
    print(f"\n=== {tag} replicate sizes ===")
    for k in ["lambda_", "delta", "a", "b", "c"]:
        print(f"{k:>7s}: {len(reps[k])}")


# =========================================================
# Q1: one-fit on arrays (simple estimates) + diagnostics
# =========================================================

def simple_estimate_fit_from_arrays(
    E0: np.ndarray,
    E: np.ndarray,
    check_physical: bool = True,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """
    Q1 'simple estimate' pipeline using arrays (no file I/O), with diagnostics.

    Steps:
      1) Group E by E0.
      2) Compute per-E0 sample stats: mu_samp, mu_err, sigma_samp, sigma_err.
      3) Trend fits:
           mu(E0)   = lambda * E0 + delta
           R(E0)    = sqrt(a^2/E0 + b^2/E0^2 + c^2) (fit via sigma_samp/E0)

    Returns
    -------
    params : dict
        {"lambda_","delta","a","b","c"} best-fit values
    info : dict
        Single-fit diagnostics (0/1 counters).
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have same shape")

    unique_E0, groups = group_by_E0(E0, E)
    E0_vals, mu_samp, mu_err, sigma_samp, sigma_err = compute_sample_stats(unique_E0, groups)

    info: Dict[str, int] = {
        "n_groups": int(len(E0_vals)),
        "mean_invalid": 0,
        "res_invalid": 0,
        "mean_inaccurate": 0,
        "res_inaccurate": 0,
        "a_negative": 0,
        "b_negative": 0,
        "c_negative": 0,
    }

    mean_result = fit_mean(E0_vals, mu_samp, mu_err)
    res_result  = fit_resolution(E0_vals, sigma_samp, sigma_err)

    if not mean_result["is_valid"]:
        info["mean_invalid"] = 1
    if not res_result["is_valid"]:
        info["res_invalid"] = 1

    if not mean_result["has_accurate_covar"]:
        info["mean_inaccurate"] = 1
    if not res_result["has_accurate_covar"]:
        info["res_inaccurate"] = 1

    m_mean = mean_result["minuit"]
    m_res  = res_result["minuit"]

    params = {
        "lambda_": float(m_mean.values["lambda_"]),
        "delta":  float(m_mean.values["delta"]),
        "a":      float(m_res.values["a"]),
        "b":      float(m_res.values["b"]),
        "c":      float(m_res.values["c"]),
    }

    if check_physical:
        info["a_negative"] = int(params["a"] < 0)
        info["b_negative"] = int(params["b"] < 0)
        info["c_negative"] = int(params["c"] < 0)

    return params, info


def bootstrap_simple_fit(
    E0: np.ndarray,
    E: np.ndarray,
    idx: np.ndarray,
    check_physical: bool = True,
    drop_failed: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """
    Bootstrap Q1 pipeline (sample stats per E0 + trend fits), Q2-style interface.

    Returns
    -------
    reps : dict of arrays for lambda_, delta, a, b, c
    summary : dict with keys:
        B_total, B_success, B_failed,
        sum_mean_invalid, sum_res_invalid,
        sum_mean_inaccurate, sum_res_inaccurate,
        sum_a_negative, sum_b_negative, sum_c_negative
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have same shape")

    B = int(idx.shape[0])
    out_lists = {k: [] for k in ["lambda_", "delta", "a", "b", "c"]}

    summary: Dict[str, int] = {
        "B_total": B,
        "B_success": 0,
        "B_failed": 0,
        "sum_mean_invalid": 0,
        "sum_res_invalid": 0,
        "sum_mean_inaccurate": 0,
        "sum_res_inaccurate": 0,
        "sum_a_negative": 0,
        "sum_b_negative": 0,
        "sum_c_negative": 0,
    }

    for b in range(B):
        ii = idx[b]
        try:
            params, info = simple_estimate_fit_from_arrays(
                E0[ii], E[ii], check_physical=check_physical
            )

            summary["sum_mean_invalid"] += info["mean_invalid"]
            summary["sum_res_invalid"] += info["res_invalid"]
            summary["sum_mean_inaccurate"] += info["mean_inaccurate"]
            summary["sum_res_inaccurate"] += info["res_inaccurate"]
            summary["sum_a_negative"] += info["a_negative"]
            summary["sum_b_negative"] += info["b_negative"]
            summary["sum_c_negative"] += info["c_negative"]

            failed = (info["mean_invalid"] == 1) or (info["res_invalid"] == 1)
            if failed:
                summary["B_failed"] += 1
                if not drop_failed:
                    raise RuntimeError("Q1 replicate has invalid fit(s)")
                continue

            for k in out_lists:
                out_lists[k].append(params[k])

            summary["B_success"] += 1

        except Exception:
            summary["B_failed"] += 1
            if not drop_failed:
                raise

    reps = {k: np.asarray(out_lists[k], dtype=float) for k in out_lists}
    return reps, summary

# =========================================================
# Q2: one-fit on arrays (individual MLE per E0 + trends) + diagnostics
# =========================================================

def individual_trend_fit_from_arrays(
    E0: np.ndarray,
    E: np.ndarray,
    E0_grid: Optional[np.ndarray] = None,
    min_group_size: int = 2,
) -> Tuple[Dict[str, float], Dict[str, int]]:
    """
    Run Q2 pipeline on one dataset (E0, E):

      1) For each E0 group, do unbinned Normal MLE of E.
      2) QC: missing groups, too-small groups, invalid fits, inaccurate covar.
      3) Fit trend models (lambda, delta) and (a, b, c) using chi2 fits.

    Returns
    -------
    params : {"lambda_","delta","a","b","c"}
        Best-fit trend parameters for this replicate.
    info : dict
        Diagnostic counters for this replicate.
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have same shape")

    # 1) individual fits per E0
    unique_E0_rep, indiv = fit_individual_normals_of_E_by_E0(E0, E)

    # Which E0 list we *expect* (canonical grid) vs just "whatever appears"
    if E0_grid is None:
        E0_vals = np.asarray(unique_E0_rep, dtype=float)
    else:
        E0_vals = np.asarray(E0_grid, dtype=float)

    info: Dict[str, int] = {
        "n_groups_expected": int(len(E0_vals)),
        "n_groups_present": int(len(unique_E0_rep)),
        "n_groups_missing": 0,
        "n_groups_too_small": 0,
        "n_indiv_invalid": 0,
        "n_indiv_inaccurate": 0,
        "trend_mean_invalid": 0,
        "trend_res_invalid": 0,
    }

    # Build lists in sync to avoid misalignment
    E0_used_list = []
    for e0 in E0_vals:
        e0f = float(e0)

        if e0f not in indiv:
            info["n_groups_missing"] += 1
            continue

        n_in_group = int(np.count_nonzero(E0 == e0f))
        if n_in_group < min_group_size:
            info["n_groups_too_small"] += 1
            continue

        r = indiv[e0f]
        if not r.is_valid:
            info["n_indiv_invalid"] += 1
            continue

        if not r.has_accurate_covar:
            info["n_indiv_inaccurate"] += 1
            # keep it, just count it

        E0_used_list.append(e0f)

    E0_used = np.asarray(E0_used_list, dtype=float)
    if len(E0_used) < 3:
        raise RuntimeError(f"Not enough valid E0 groups for trend fit: {len(E0_used)}")

    # Trend fits reuse your existing function
    indiv_subset = {float(e0): indiv[float(e0)] for e0 in E0_used}
    mean_result, res_result = fit_trends_from_individual_fits(E0_used, indiv_subset)

    if not mean_result["is_valid"]:
        info["trend_mean_invalid"] = 1
    if not res_result["is_valid"]:
        info["trend_res_invalid"] = 1

    m_mean = mean_result["minuit"]
    m_res  = res_result["minuit"]

    params = {
        "lambda_": float(m_mean.values["lambda_"]),
        "delta":  float(m_mean.values["delta"]),
        "a":      float(m_res.values["a"]),
        "b":      float(m_res.values["b"]),
        "c":      float(m_res.values["c"]),
    }
    return params, info


def bootstrap_individual_fit(
    E0: np.ndarray,
    E: np.ndarray,
    idx: np.ndarray,
    E0_grid: Optional[np.ndarray] = None,
    min_group_size: int = 2,
    drop_failed: bool = True,
    check_physical: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """
    Bootstrap Q2 pipeline (individual unbinned fits per E0 + trend fits).

    Returns
    -------
    reps : dict of arrays for lambda_, delta, a, b, c
    summary : dict with keys:
        B_total, B_success, B_failed,
        sum_groups_missing, sum_groups_too_small,
        sum_indiv_invalid, sum_indiv_inaccurate,
        sum_trend_mean_invalid, sum_trend_res_invalid,
        sum_a_negative, sum_b_negative, sum_c_negative
    """
    E0 = np.asarray(E0, dtype=float)
    E = np.asarray(E, dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have same shape")

    B = int(idx.shape[0])
    out_lists = {k: [] for k in ["lambda_", "delta", "a", "b", "c"]}

    summary: Dict[str, int] = {
        "B_total": B,
        "B_success": 0,
        "B_failed": 0,
        "sum_groups_missing": 0,
        "sum_groups_too_small": 0,
        "sum_indiv_invalid": 0,
        "sum_indiv_inaccurate": 0,
        "sum_trend_mean_invalid": 0,
        "sum_trend_res_invalid": 0,
        "sum_a_negative": 0,
        "sum_b_negative": 0,
        "sum_c_negative": 0,
    }

    for b in range(B):
        ii = idx[b]
        try:
            params, info = individual_trend_fit_from_arrays(
                E0[ii], E[ii],
                E0_grid=E0_grid,
                min_group_size=min_group_size,
            )

            # --- physical diagnostics (do not affect success/fail) ---
            if check_physical:
                a_val = float(params["a"])
                b_val = float(params["b"])
                c_val = float(params["c"])
                summary["sum_a_negative"] += int(a_val < 0)
                summary["sum_b_negative"] += int(b_val < 0)
                summary["sum_c_negative"] += int(c_val < 0)

            # keep replicate outputs
            for k in out_lists:
                out_lists[k].append(params[k])

            summary["B_success"] += 1
            summary["sum_groups_missing"] += info["n_groups_missing"]
            summary["sum_groups_too_small"] += info["n_groups_too_small"]
            summary["sum_indiv_invalid"] += info["n_indiv_invalid"]
            summary["sum_indiv_inaccurate"] += info["n_indiv_inaccurate"]
            summary["sum_trend_mean_invalid"] += info["trend_mean_invalid"]
            summary["sum_trend_res_invalid"] += info["trend_res_invalid"]

        except Exception:
            summary["B_failed"] += 1
            if not drop_failed:
                raise

    reps = {k: np.asarray(out_lists[k], dtype=float) for k in out_lists}
    return reps, summary



def bootstrap_simultaneous_fit(
    E0: np.ndarray,
    E: np.ndarray,
    idx: np.ndarray,
    *,
    mean_result_q2: Optional[dict] = None,
    res_result_q2: Optional[dict] = None,
    start: Optional[Dict[str, float]] = None,
    check_physical: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """
    Non-parametric bootstrap for Q3 simultaneous unbinned fit.

    Style intentionally matches Q1/Q2:
      - summary uses B_total / B_success / B_failed
      - reps is a dict of parameter -> ndarray
      - physical constraints are NOT enforced, only checked
    """

    E0 = np.asarray(E0, dtype=float)
    E  = np.asarray(E,  dtype=float)
    if E0.shape != E.shape:
        raise ValueError("E0 and E must have same shape")

    B = int(idx.shape[0])

    # collect bootstrap outputs
    reps = {
        "lambda_": [],
        "delta": [],
        "a": [],
        "b": [],
        "c": [],
    }

    summary: Dict[str, int] = {
        "B_total": B,
        "B_success": 0,
        "B_failed": 0,
        "sum_fit_invalid": 0,
        "sum_fit_inaccurate": 0,
        "sum_a_negative": 0,
        "sum_b_negative": 0,
        "sum_c_negative": 0,
    }

    for b in range(B):
        ii = idx[b]
        try:
            fit = fit_simultaneous_unbinned(
                E0[ii], E[ii],
                mean_result_q2=mean_result_q2,
                res_result_q2=res_result_q2,
                start=start,
            )

            # --- diagnostics ---
            fit_invalid = int(not fit.is_valid)
            fit_inaccurate = int(not fit.has_accurate_covar)

            a_val = float(fit.params["a"][0])
            b_val = float(fit.params["b"][0])
            c_val = float(fit.params["c"][0])

            summary["sum_fit_invalid"] += fit_invalid
            summary["sum_fit_inaccurate"] += fit_inaccurate

            if check_physical:
                summary["sum_a_negative"] += int(a_val < 0)
                summary["sum_b_negative"] += int(b_val < 0)
                summary["sum_c_negative"] += int(c_val < 0)

            # if invalid → failed replicate
            if fit_invalid:
                summary["B_failed"] += 1
                continue

            # otherwise keep
            reps["lambda_"].append(float(fit.params["lambda_"][0]))
            reps["delta"].append(float(fit.params["delta"][0]))
            reps["a"].append(a_val)
            reps["b"].append(b_val)
            reps["c"].append(c_val)

            summary["B_success"] += 1

        except Exception:
            summary["B_failed"] += 1

    # convert lists → arrays
    reps = {k: np.asarray(v, dtype=float) for k, v in reps.items()}
    return reps, summary

def plot_bootstrap_distributions(
    reps: Dict[str, np.ndarray],
    params: Sequence[str] = ("lambda_", "delta", "a", "b", "c"),
    labels: Sequence[str] = (r"$\lambda$", r"$\delta$", r"$a$", r"$b$", r"$c$"),
    bins: int = 40,
    figsize=(18, 4),
):
    """
    Plot bootstrap distributions for fitted parameters.

    Parameters
    ----------
    reps : dict
        Dictionary mapping parameter name -> bootstrap array
        (e.g. reps_q2 or reps_q3).
    params : sequence of str
        Parameter keys to plot, in order.
    labels : sequence of str
        Axis labels (LaTeX strings) corresponding to params.
    bins : int
        Number of histogram bins.
    figsize : tuple
        Figure size passed to plt.subplots.
    """
    if len(params) != len(labels):
        raise ValueError("params and labels must have the same length")

    fig, axes = plt.subplots(
        1, len(params),
        figsize=figsize,
        constrained_layout=True,
    )

    for ax, p, lab in zip(axes, params, labels):
        ax.hist(
            reps[p],
            bins=bins,
            histtype="step",
            linewidth=1.5,
        )
        ax.set_xlabel(lab)
        ax.set_ylabel("Counts")
        ax.set_title(f"Bootstrap distribution of {lab}")

    return fig, axes


def plot_bootstrap_overlap_hist(
    reps_by_method: dict,
    *,
    bins: int = 40,
):
    """
    reps_by_method: dict[str, dict[str, np.ndarray]]
        e.g. {"Q1": reps_q1, "Q2": reps_q2, "Q3": reps_q3}
        where reps_qk[param] is a 1D array of bootstrap values
    """
    params = ["lambda_", "delta", "a", "b", "c"]
    labels = [r"$\lambda$", r"$\Delta$", r"$a$", r"$b$", r"$c$"]

    # layout matches the coursework screenshot: 2x3 with one empty panel
    fig, ax = plt.subplots(2, 3, figsize=(19.2, 9.6))
    ax[0, 2].set_visible(False)

    panel_map = {
        "lambda_": ax[0, 0],
        "delta":   ax[0, 1],
        "a":       ax[1, 0],
        "b":       ax[1, 1],
        "c":       ax[1, 2],
    }

    # global bin edges per parameter (so overlays are comparable)
    for p, lab in zip(params, labels):
        axt = panel_map[p]

        # gather all samples for this parameter across methods
        all_samples = []
        for method, reps in reps_by_method.items():
            if p in reps and len(reps[p]) > 0:
                all_samples.append(np.asarray(reps[p], dtype=float))
        if len(all_samples) == 0:
            axt.set_xlabel(lab)
            continue

        all_concat = np.concatenate(all_samples)
        edges = np.histogram_bin_edges(all_concat, bins=bins)

        # overlay each method as a step histogram
        for method, reps in reps_by_method.items():
            if p not in reps or len(reps[p]) == 0:
                continue
            axt.hist(
                reps[p],
                bins=edges,
                histtype="step",
                linewidth=1.5,
                label=method,
            )

        axt.set_xlabel(lab)
        axt.set_ylabel("Counts")

    # one legend for the whole figure
    handles, labels_leg = ax[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels_leg,
            loc="upper right",
            frameon=False,
            fontsize=30,        
            handlelength=6.0,  
            handletextpad=3.0,  )

    fig.tight_layout()
    return fig, ax

def bootstrap_mean_std(reps: dict) -> dict:
    """
    Compute bootstrap mean and standard deviation for each parameter.

    Parameters
    ----------
    reps : dict[str, np.ndarray]
        parameter -> bootstrap samples

    Returns
    -------
    out : dict
        {
            "values": {param: mean},
            "errors": {param: std},
        }
    """
    values = {}
    errors = {}

    for p, samples in reps.items():
        x = np.asarray(samples, dtype=float)

        if x.size < 2:
            raise ValueError(f"Not enough bootstrap samples for '{p}'")

        values[p] = float(np.mean(x))
        errors[p] = float(np.std(x, ddof=1))

    return {"values": values, "errors": errors}


def bootstrap_median_ci(
    reps: dict,
    cl: float = 0.68,
) -> dict:
    """
    Compute bootstrap median and percentile-based confidence intervals
    for each parameter.

    Parameters
    ----------
    reps : dict[str, np.ndarray]
        parameter -> bootstrap samples
    cl : float, optional
        confidence level (default: 0.68)

    Returns
    -------
    out : dict
        {
            "values": {param: median},
            "errors": {
                param: {
                    "low":  median - q_low,
                    "high": q_high - median,
                }
            },
            "intervals": {
                param: (q_low, q_high)
            }
        }
    """
    if not (0.0 < cl < 1.0):
        raise ValueError("cl must be in (0, 1)")

    alpha = 1.0 - cl
    q_low = 100.0 * alpha / 2.0
    q_high = 100.0 * (1.0 - alpha / 2.0)

    values = {}
    errors = {}
    intervals = {}

    for p, samples in reps.items():
        x = np.asarray(samples, dtype=float)

        if x.size < 2:
            raise ValueError(f"Not enough bootstrap samples for '{p}'")

        med = float(np.median(x))
        lo, hi = np.percentile(x, [q_low, q_high])

        values[p] = med
        errors[p] = {
            "low":  med - lo,
            "high": hi - med,
        }
        intervals[p] = (float(lo), float(hi))

    return {
        "values": values,
        "errors": errors,
        "intervals": intervals,
    }


def plot_bootstrap_hist_with_centrals(
    reps_list: list[dict],
    q_labels: list[str],
    params: tuple[str, ...] = ("a", "b", "c"),
    cl: float = 0.68,
    bins: int = 50,
    individual_fit: dict | None = None,
    outfile: str | None = None,
):
    if len(reps_list) != len(q_labels):
        raise ValueError("reps_list and q_labels must have the same length")

    nrows = len(params)
    ncols = len(reps_list)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5.2 * ncols, 3.8 * nrows),
        constrained_layout=True
    )

    if nrows == 1:
        axes = np.array([axes])
    if ncols == 1:
        axes = axes.reshape(nrows, 1)

    for j, (reps, qlab) in enumerate(zip(reps_list, q_labels)):
        mean_out = bootstrap_mean_std(reps)
        med_out = bootstrap_median_ci(reps, cl=cl)

        for i, p in enumerate(params):
            ax = axes[i, j]
            x = np.asarray(reps[p], dtype=float)

            # -------------------------------------------------
            # Histogram
            # -------------------------------------------------
            ax.hist(
                x,
                bins=bins,
                histtype="step",
                color="0.4",
                linewidth=1.5
            )

            # y positions for errorbars
            ymax = ax.get_ylim()[1]
            y_mean = 0.90 * ymax
            y_med = 0.80 * ymax

            # -------------------------------------------------
            # Individual fit (red vertical line)
            # -------------------------------------------------
            if individual_fit is not None:
                ax.axvline(
                    individual_fit[p],
                    color="red",
                    linewidth=2.2,
                    label="individual fit"
                )

            # -------------------------------------------------
            # Mean ± std (blue)
            # -------------------------------------------------
            mu = mean_out["values"][p]
            sig = mean_out["errors"][p]

            ax.axvline(
                mu,
                color="tab:blue",
                linewidth=2.0,
                label="bootstrap mean"
            )

            ax.errorbar(
                mu,
                y_mean,
                xerr=sig,
                fmt="o",
                color="tab:blue",
                capsize=4,
                markersize=4,
                label="mean ± std"
            )

            # -------------------------------------------------
            # Median + percentile CI (black)
            # -------------------------------------------------
            med = med_out["values"][p]
            lo, hi = med_out["intervals"][p]

            ax.axvline(
                med,
                color="black",
                linestyle="--",
                linewidth=2.0,
                label="bootstrap median"
            )

            ax.errorbar(
                med,
                y_med,
                xerr=np.array([[med - lo], [hi - med]]),
                fmt="o",
                color="black",
                capsize=4,
                markersize=4,
                label=f"median {int(cl*100)}% CI"
            )

            # -------------------------------------------------
            # Labels
            # -------------------------------------------------
            if i == 0:
                ax.set_title(qlab, fontsize=14)
            if j == 0:
                ax.set_ylabel(f"Counts\n{p}", fontsize=12)
            ax.set_xlabel(p, fontsize=12)

            # Legend only once per column
            if i == 0:
                ax.legend(frameon=False, fontsize=10)

    if outfile is not None:
        fig.savefig(outfile, bbox_inches="tight")

    return fig, axes


def plot_parameter_comparison_6(
    results_by_method: dict,
    *,
    param_names=None,
    method_order=None,
    method_labels=None,
    figsize=(6.8, 7.5),
    rotation=20,
):
    """
    Plot parameter estimates with uncertainties for multiple estimation methods,
    using one subplot per parameter (small multiples).

    Parameters
    ----------
    results_by_method : dict
        Structure:
            results_by_method[method]["values"][param] -> float
            results_by_method[method]["errors"][param] -> float

        Example:
            {
              "Q1_orig": {"values": {...}, "errors": {...}},
              "Q1_boot": {"values": {...}, "errors": {...}},
              ...
            }

    param_names : list[str] or None
        Which parameters to plot. If None, inferred from the first method.

    method_order : list[str] or None
        Explicit order of methods on the x-axis. If None, use dict keys order.

    method_labels : dict[str, str] or None
        Optional mapping method_key -> label to display on x-axis.

    figsize : tuple
        Figure size.

    rotation : float
        Rotation angle for x tick labels.

    Returns
    -------
    fig, axes
    """
    if not results_by_method:
        raise ValueError("results_by_method is empty")

    # Decide method list (x-axis categories)
    if method_order is None:
        methods = list(results_by_method.keys())
    else:
        missing = [m for m in method_order if m not in results_by_method]
        if missing:
            raise KeyError(f"method_order contains missing methods: {missing}")
        methods = list(method_order)

    if len(methods) != 6:
        raise ValueError(f"Expected 6 methods, got {len(methods)}: {methods}")

    # Infer params if not provided
    if param_names is None:
        first = results_by_method[methods[0]]
        param_names = list(first["values"].keys())

    # Basic validation: all methods contain all params
    for m in methods:
        if "values" not in results_by_method[m] or "errors" not in results_by_method[m]:
            raise KeyError(f"Method '{m}' must have 'values' and 'errors'")
        for p in param_names:
            if p not in results_by_method[m]["values"]:
                raise KeyError(f"Missing values[{p}] for method '{m}'")
            if p not in results_by_method[m]["errors"]:
                raise KeyError(f"Missing errors[{p}] for method '{m}'")

    n_params = len(param_names)
    fig, axes = plt.subplots(
        nrows=n_params,
        ncols=1,
        figsize=figsize,
        sharex=True,
        constrained_layout=True,
    )
    if n_params == 1:
        axes = [axes]

    x = np.arange(len(methods))

    for i, p in enumerate(param_names):
        ax = axes[i]

        y = np.array([results_by_method[m]["values"][p] for m in methods], dtype=float)
        ye = np.array([results_by_method[m]["errors"][p] for m in methods], dtype=float)
        ax.errorbar(
            x, y, yerr=ye,
            fmt="o",
            capsize=3,
            elinewidth=1,
        )


        # label inside panel
        ax.text(0.02, 0.85, p, transform=ax.transAxes)

        # auto y-limits with padding
        ymin = np.min(y - ye)
        ymax = np.max(y + ye)
        pad = 0.2 * (ymax - ymin) if ymax > ymin else 1.0
        ax.set_ylim(ymin - pad, ymax + pad)

        ax.grid(True, alpha=0.3)

    # x labels
    axes[-1].set_xticks(x)
    if method_labels is None:
        tick_labels = methods
    else:
        tick_labels = [method_labels.get(m, m) for m in methods]

    axes[-1].set_xticklabels(tick_labels, rotation=rotation, ha="right")
    axes[-1].set_xlabel("estimation type")

    fig.supylabel("estimate ± error")
    return fig, axes


def bootstrap_median_ci_summary(
    reps: dict,
    cl: float = 0.68,
    keymap: dict | None = None,
) -> dict:
    """
    Compute bootstrap median and percentile-based confidence intervals,
    then return a compact summary with remapped keys and a single
    representative error per parameter.

    The error is defined as:
        max(median - lo, hi - median)

    Parameters
    ----------
    reps : dict[str, np.ndarray]
        parameter -> bootstrap samples
    cl : float, optional
        confidence level (default: 0.68)
    keymap : dict, optional
        mapping from original parameter names to output names

    Returns
    -------
    out : dict
        {
            "values": {param: median},
            "errors": {param: error},
        }
    """
    if not (0.0 < cl < 1.0):
        raise ValueError("cl must be in (0, 1)")

    alpha = 1.0 - cl
    q_low = 100.0 * alpha / 2.0
    q_high = 100.0 * (1.0 - alpha / 2.0)

    values = {}
    errors = {}

    for p, samples in reps.items():
        x = np.asarray(samples, dtype=float)

        if x.size < 2:
            raise ValueError(f"Not enough bootstrap samples for '{p}'")

        med = float(np.median(x))
        lo, hi = np.percentile(x, [q_low, q_high])

        out_key = keymap.get(p, p) if keymap else p
        err = max(med - lo, hi - med)

        values[out_key] = med
        errors[out_key] = err

    return {
        "values": values,
        "errors": errors,
    }

def make_parameter_table(
    results_by_method: dict,
    *,
    param_names,
    method_order=None,
    method_labels=None,
    fmt_value="{:.4f}",
    fmt_error="{:.4f}",
) -> pd.DataFrame:
    """
    Create a table of parameter estimates in the form value ± error.

    Parameters
    ----------
    results_by_method : dict
        method -> {"values": ..., "errors": ...}
    param_names : list[str]
        parameters to include as columns
    method_order : list[str], optional
        order of methods (keys of results_by_method)
    method_labels : dict, optional
        mapping from method key to display label
    """
    if method_order is None:
        method_order = list(results_by_method.keys())

    table = {}

    for p in param_names:
        col = []
        for m in method_order:
            v = results_by_method[m]["values"][p]
            e = results_by_method[m]["errors"][p]
            col.append(f"{fmt_value.format(v)} ± {fmt_error.format(e)}")
        table[p] = col

    # build index labels
    if method_labels is None:
        index = method_order
    else:
        index = [method_labels.get(m, m) for m in method_order]

    df = pd.DataFrame(table, index=index)
    df.index.name = "method"

    return df
