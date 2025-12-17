"""Dummy functionality of Question1:Plotting Simple Estimates"""

from iminuit import Minuit
import numpy as np
import matplotlib.pyplot as plt
from collections.abc import Callable


def load_sample_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load the sample.csv file containing two columns: E0 and E.

    Parameters
    ----------
    path : str
        Path to the CSV file. The file must contain a header row.

    Returns
    -------
    E0 : ndarray of shape (N,)
        True energies E0 for each recorded measurement.
    E : ndarray of shape (N,)
        Measured reconstructed energies.
    """
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    E0 = data[:, 0]
    E = data[:, 1]
    return E0, E


def group_by_E0(E0: np.ndarray, E: np.ndarray):
    """
    Group all measured energies according to their true energy E0.

    Parameters
    ----------
    E0 : ndarray of shape (N,)
        True energies.
    E : ndarray of shape (N,)
        Measured energies.

    Returns
    -------
    unique_E0 : ndarray
        Sorted array of unique E0 values appearing in the dataset.

    groups : dict[float, ndarray]
        Dictionary mapping each E0 value to an array containing
        all measurements E corresponding to that true energy.
    """
    unique_E0 = np.unique(E0)
    groups = {}
    for e0 in unique_E0:
        mask = (E0 == e0)
        groups[e0] = E[mask]
    return unique_E0, groups


# =========================================================
# Histogram for E − E0 (Figures 1.1 and 1.2)
# =========================================================

def plot_diff_total(path: str, bins: int = 100):
    """
    Plot the histogram of (E - E0) for the entire dataset.

    Parameters
    ----------
    path : str
        Path to sample.csv.
    bins : int, optional
        Number of histogram bins. Default is 100.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    ax : matplotlib.axes.Axes
        Axis containing the histogram plot.
    """
    E0, E = load_sample_csv(path)
    diff = E - E0

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.hist(diff, bins=bins, histtype="step", linewidth=1.0)

    ax.set_xlabel(r"$E - E_0$")
    ax.set_ylabel("Counts")
    ax.set_title(r"Total Sample: Distribution of $E - E_0$")

    return fig, ax


def plot_diff_by_group(path: str, bins: int = 50):
    """
    Plot overlaid histograms of (E - E0) for each unique E0.

    Parameters
    ----------
    path : str
        Path to sample.csv.
    bins : int, optional
        Number of bins for each group histogram. Default is 50.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure.
    ax : matplotlib.axes.Axes
        Axes with all overlaid histograms.
    """
    E0, E = load_sample_csv(path)
    unique_E0, groups = group_by_E0(E0, E)

    diff_groups = {e0: groups[e0] - e0 for e0 in unique_E0}

    fig, ax = plt.subplots(figsize=(6.4, 4.8))

    for e0 in unique_E0:
        diff_vals = diff_groups[e0]
        ax.hist(
            diff_vals,
            bins=bins,
            histtype="step",
            linewidth=1.0,
            label=f"E0 = {e0:.1f}",
        )

    ax.set_xlabel(r"$E - E_0$")
    ax.set_ylabel("Counts")
    ax.set_title(r"Overlay of $E - E_0$ for each $E_0$")
    ax.legend(fontsize=8)

    return fig, ax


# =========================================================
# Compute per-E0 sample statistics
# =========================================================

def compute_sample_stats(unique_E0: np.ndarray, groups: dict):
    """
    Compute sample statistics for each E0 group.

    For every E0 value, compute:
    - Sample mean μ
    - Standard error of the mean: μ_err = σ / sqrt(N)
    - Unbiased sample standard deviation: σ (dividing by N - 1)
    - Standard error of σ: σ_err ≈ σ / sqrt(2(N - 1))

    Parameters
    ----------
    unique_E0 : ndarray
        Sorted list of distinct E0 values.
    groups : dict[float, ndarray]
        Dictionary mapping E0 → array of measurements.

    Returns
    -------
    E0_vals : ndarray
        Same as unique_E0 (returned for convenience).
    mu : ndarray
        Sample means for each E0.
    mu_err : ndarray
        Standard errors of the sample means.
    sigma : ndarray
        Unbiased sample standard deviations.
    sigma_err : ndarray
        Standard errors of the sample standard deviations.
    """
    mu_list = []
    mu_err_list = []
    sigma_list = []
    sigma_err_list = []

    for e0 in unique_E0:
        vals = groups[e0]
        N = len(vals)

        # sample mean
        mu = np.sum(vals) / N

        # unbiased sample variance
        var = np.sum((vals - mu) ** 2) / (N - 1)
        sigma = np.sqrt(var)

        # standard error of mean
        sem = sigma / np.sqrt(N)

        # approx standard error of sample std
        ses = sigma / np.sqrt(2 * (N - 1))

        mu_list.append(mu)
        mu_err_list.append(sem)
        sigma_list.append(sigma)
        sigma_err_list.append(ses)

    return (
        unique_E0,
        np.array(mu_list),
        np.array(mu_err_list),
        np.array(sigma_list),
        np.array(sigma_err_list),
    )

def load_and_compute_stats(path: str):
    """
    Load sample.csv and compute:
        E0_vals, mu_samp, mu_err, sigma_samp, sigma_err
    (Everything needed for fits and plots)

    Returns
    -------
    tuple of ndarrays
    """
    E0, E = load_sample_csv(path)
    unique_E0, groups = group_by_E0(E0, E)
    return compute_sample_stats(unique_E0, groups)

# =========================================================
# Plot sample mean & sample std vs E0
# =========================================================

def plot_sample_stats(path: str):
    """
    Plot sample mean μ and sample standard deviation σ
    as functions of the true energy E0.

    Two subplots are generated:
    1. μ_samp(E0) with error bars from μ_err
    2. σ_samp(E0) with error bars from σ_err

    Parameters
    ----------
    path : str
        Path to sample.csv.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure containing two subplots.
    ax : ndarray of Axes
        Array of axes objects: ax[0] = mean plot, ax[1] = std plot.
    """
    # Load and group data
    E0, E = load_sample_csv(path)
    unique_E0, groups = group_by_E0(E0, E)

    # Compute statistics
    E0_vals, mu_samp, mu_err, sigma_samp, sigma_err = \
        compute_sample_stats(unique_E0, groups)

    fig, ax = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # --- Subplot 1: mean ---
    ax[0].errorbar(
        E0_vals, mu_samp, yerr=mu_err,
        fmt="o", markersize=4, capsize=3
    )
    ax[0].set_xlabel(r"$E_0$")
    ax[0].set_ylabel(r"Sample mean $\mu_{\rm samp}$ of $E$")
    ax[0].set_title(r"Sample mean vs $E_0$")

    # --- Subplot 2: std ---
    ax[1].errorbar(
        E0_vals, sigma_samp, yerr=sigma_err,
        fmt="o", markersize=4, capsize=3
    )
    ax[1].set_xlabel(r"$E_0$")
    ax[1].set_ylabel(r"Sample std $\sigma_{\rm samp}$ of $E$")
    ax[1].set_title(r"Sample standard deviation vs $E_0$")

    return fig, ax


# =========================================================
# Model functions
# =========================================================

def mean_model(E0, lambda_, delta):
    """
    Mean response model.

    The detector mean response is assumed to follow a linear relation:
    
    .. math::
        \\mu(E_0) = \\lambda E_0 + \\delta

    Parameters
    ----------
    E0 : array_like or float
        True energy (or array of true energies).
    lambda_ : float
        Slope parameter :math:`\\lambda` of the linear response.
    delta : float
        Intercept parameter :math:`\\delta` of the linear response.

    Returns
    -------
    mu : ndarray or float
        Predicted mean response :math:`\\mu(E_0)`.
    """
    return lambda_ * E0 + delta


def resolution_R(E0, a, b, c):
    """
    Relative (fractional) energy resolution model.

    The fractional resolution is parametrised as

    .. math::
        R(E_0) = \\sqrt{\\frac{a^2}{E_0} + \\frac{b^2}{E_0^2} + c^2} ,

    where:

    * :math:`a` is the stochastic term,
    * :math:`b` is the noise term,
    * :math:`c` is the constant term.

    Parameters
    ----------
    E0 : array_like or float
        True energy (or array of true energies). Must be strictly positive.
    a : float
        Stochastic term.
    b : float
        Noise term.
    c : float
        Constant term.

    Returns
    -------
    R : ndarray or float
        Relative resolution :math:`R(E_0)`.
    """
    E0 = np.asarray(E0)
    return np.sqrt(a * a / E0 + b * b / (E0 * E0) + c * c)


def sigma_model(E0, a, b, c):
    """
    Absolute energy resolution model.

    The absolute width :math:`\\sigma(E_0)` is obtained from the
    fractional resolution model via

    .. math::
        \\sigma(E_0) = R(E_0)\\,E_0 ,

    where :math:`R(E_0)` is given by :func:`resolution_R`.

    Parameters
    ----------
    E0 : array_like or float
        True energy (or array of true energies).
    a : float
        Stochastic term entering :func:`resolution_R`.
    b : float
        Noise term entering :func:`resolution_R`.
    c : float
        Constant term entering :func:`resolution_R`.

    Returns
    -------
    sigma : ndarray or float
        Absolute resolution :math:`\\sigma(E_0)`.
    """
    E0 = np.asarray(E0)
    return resolution_R(E0, a, b, c) * E0


def mean_bias_model(E0, lambda_, delta):
    """
    Model for the mean bias :math:`\\mu(E_0) - E_0`.

    The bias is defined as the difference between the predicted mean
    response and the true energy:

    .. math::
        \\text{bias}(E_0) = \\mu(E_0) - E_0
                          = (\\lambda E_0 + \\delta) - E_0 .

    Parameters
    ----------
    E0 : array_like or float
        True energy (or array of true energies).
    lambda_ : float
        Slope parameter :math:`\\lambda` of the mean response.
    delta : float
        Intercept parameter :math:`\\delta` of the mean response.

    Returns
    -------
    bias : ndarray or float
        Mean bias :math:`\\mu(E_0) - E_0`.
    """
    return mean_model(E0, lambda_, delta) - E0


# =========================================================
# Chi-square functions
# =========================================================

def chi2_mean(lambda_, delta, E0, mu, mu_err):
    """
    Chi-square for the mean response model.

    The model is

    .. math::
        \\mu(E_0) = \\lambda E_0 + \\delta ,

    and the chi-square is constructed as

    .. math::
        \\chi^2 = \\sum_i \\frac{(\\mu_i - \\mu(E_{0,i}))^2}{\\sigma_{\\mu,i}^2} .

    Parameters
    ----------
    lambda_ : float
        Slope parameter of the mean response model.
    delta : float
        Intercept parameter of the mean response model.
    E0 : array_like
        True energies :math:`E_{0,i}`.
    mu : array_like
        Measured sample means :math:`\\mu_i` at each :math:`E_{0,i}`.
    mu_err : array_like
        Uncertainties :math:`\\sigma_{\\mu,i}` on the sample means.

    Returns
    -------
    chi2 : float
        Value of the chi-square function.
    """
    E0 = np.asarray(E0)
    mu = np.asarray(mu)
    mu_err = np.asarray(mu_err)

    model = mean_model(E0, lambda_, delta)
    return np.sum(((mu - model) / mu_err) ** 2)


def chi2_resolution(a, b, c, E0, sigma, sigma_err):
    """
    Chi-square for the fractional energy resolution model.

    The fractional resolution is defined as

    .. math::
        R(E_0) = \\frac{\\sigma(E_0)}{E_0}
               = \\sqrt{\\frac{a^2}{E_0} + \\frac{b^2}{E_0^2} + c^2} .

    The chi-square is then constructed in terms of :math:`R` and its
    uncertainty :math:`\\sigma_R` as

    .. math::
        \\chi^2 = \\sum_i \\frac{(R_i - R(E_{0,i}))^2}{\\sigma_{R,i}^2} ,

    where :math:`R_i = \\sigma_i / E_{0,i}` and
    :math:`\\sigma_{R,i} = \\sigma_{\\sigma,i} / E_{0,i}`.

    Parameters
    ----------
    a : float
        Stochastic term of the resolution model.
    b : float
        Noise term of the resolution model.
    c : float
        Constant term of the resolution model.
    E0 : array_like
        True energies :math:`E_{0,i}`.
    sigma : array_like
        Measured absolute resolutions :math:`\\sigma_i`.
    sigma_err : array_like
        Uncertainties on :math:`\\sigma_i`.

    Returns
    -------
    chi2 : float
        Value of the chi-square function for the resolution model.
    """
    E0 = np.asarray(E0)
    sigma = np.asarray(sigma)
    sigma_err = np.asarray(sigma_err)

    # Fractional resolution and its uncertainty
    R = sigma / E0
    R_err = sigma_err / E0

    R_model = resolution_R(E0, a, b, c)
    return np.sum(((R - R_model) / R_err) ** 2)


# =========================================================
# Fit wrappers (core)
# =========================================================

def fit_mean(E0, mu, mu_err):
    """
    Fit the mean response model by chi-square minimisation.

    The model is

    .. math::
        \\mu(E_0) = \\lambda E_0 + \\delta ,

    and the parameters :math:`\\lambda` and :math:`\\delta` are obtained
    via least-squares minimisation using :mod:`iminuit`.

    Parameters
    ----------
    E0 : array_like
        True energies :math:`E_{0,i}`.
    mu : array_like
        Measured sample means :math:`\\mu_i` at each :math:`E_{0,i}`.
    mu_err : array_like
        Uncertainties on the sample means.

    Returns
    -------
    result : dict
        Dictionary containing:

        - ``"minuit"`` : the :class:`iminuit.Minuit` instance
        - ``"chi2"`` : float, best-fit chi-square value
        - ``"ndof"`` : int, number of degrees of freedom
        - ``"chi2_ndof"`` : float, reduced chi-square
        - ``"is_valid"`` : bool, whether the fit is valid
        - ``"has_accurate_covar"`` : bool, whether the covariance
          matrix is accurate.
    """
    E0 = np.asarray(E0)
    mu = np.asarray(mu)
    mu_err = np.asarray(mu_err)

    # Initial guesses from an approximate linear trend
    lambda0 = (mu.max() - mu.min()) / (E0.max() - E0.min())
    delta0 = np.mean(mu) - lambda0 * np.mean(E0)

    m = Minuit(
        lambda lambda_, delta: chi2_mean(lambda_, delta, E0, mu, mu_err),
        lambda_=lambda0,
        delta=delta0,
    )
    m.errordef = m.LEAST_SQUARES
    m.migrad()

    chi2 = m.fval
    ndof = len(E0) - 2  # two free parameters: lambda, delta

    return {
        "minuit": m,
        "chi2": chi2,
        "ndof": ndof,
        "chi2_ndof": chi2 / ndof,
        "is_valid": m.valid,
        "has_accurate_covar": m.accurate,
    }


def fit_resolution(E0, sigma, sigma_err):
    """
    Fit the energy resolution model in terms of the fractional resolution.

    The fitted model is

    .. math::
        R(E_0) = \\frac{\\sigma(E_0)}{E_0}
               = \\sqrt{\\frac{a^2}{E_0} + \\frac{b^2}{E_0^2} + c^2} .

    The parameters :math:`a`, :math:`b` and :math:`c` are determined by
    minimising the chi-square defined in :func:`chi2_resolution`.

    Physics-motivated heuristic initial guesses are constructed from the
    high- and low-energy behaviour of the data.

    Parameters
    ----------
    E0 : array_like
        True energies :math:`E_{0,i}`.
    sigma : array_like
        Measured absolute resolutions :math:`\\sigma_i`.
    sigma_err : array_like
        Uncertainties on :math:`\\sigma_i`.

    Returns
    -------
    result : dict
        Dictionary containing:

        - ``"minuit"`` : the :class:`iminuit.Minuit` instance
        - ``"chi2"`` : float, best-fit chi-square value
        - ``"ndof"`` : int, number of degrees of freedom
        - ``"chi2_ndof"`` : float, reduced chi-square
        - ``"is_valid"`` : bool, whether the fit is valid
        - ``"has_accurate_covar"`` : bool, whether the covariance
          matrix is accurate.
    """
    E0 = np.asarray(E0)
    sigma = np.asarray(sigma)
    sigma_err = np.asarray(sigma_err)

    # Fractional resolution data
    R = sigma / E0

    # --- Physics-informed initial guesses (heuristic) ---

    # Constant term c: dominated by high-energy behaviour
    idx_max = np.argmax(E0)
    c0 = R[idx_max]

    # Noise term b: dominated at the lowest energy
    E0_min = np.min(E0)
    R_low = R[E0 == E0_min]
    b0 = np.max(R_low) * E0_min  # from R ~ b/E0 => b ~ R * E0

    # Stochastic term a: from R ~ a / sqrt(E0)
    a_est = R * np.sqrt(E0)
    a0 = np.median(a_est)

    m = Minuit(
        lambda a, b, c: chi2_resolution(a, b, c, E0, sigma, sigma_err),
        a=float(a0),
        b=float(b0),
        c=float(c0),
    )
    m.errordef = m.LEAST_SQUARES
    m.migrad()

    chi2 = m.fval
    ndof = len(E0) - 3  # three free parameters: a, b, c

    return {
        "minuit": m,
        "chi2": chi2,
        "ndof": ndof,
        "chi2_ndof": chi2 / ndof,
        "is_valid": m.valid,
        "has_accurate_covar": m.accurate,
    }


def run_mean_fit_and_print(E0, mu, mu_err):
    """
    Convenience wrapper: fit the mean model and print a summary.

    This function calls :func:`fit_mean`, prints the best-fit parameters
    and chi-square information, and attaches a ``"params"`` entry to the
    returned dictionary for convenient downstream access.

    Parameters
    ----------
    E0 : array_like
        True energies :math:`E_{0,i}`.
    mu : array_like
        Measured sample means.
    mu_err : array_like
        Uncertainties on the sample means.

    Returns
    -------
    result : dict
        Output of :func:`fit_mean` with an additional key

        - ``"params"`` : dict with entries
          ``"lambda"`` → (value, error) and
          ``"delta"`` → (value, error).
    """
    result = fit_mean(E0, mu, mu_err)
    m = result["minuit"]

    lambda_hat = m.values["lambda_"]
    delta_hat  = m.values["delta"]
    lambda_err = m.errors["lambda_"]
    delta_err  = m.errors["delta"]

    print("=== Mean Fit Results ===")
    print(f"lambda       = {lambda_hat:.6f} ± {lambda_err:.6f}")
    print(f"delta        = {delta_hat:.6f} ± {delta_err:.6f}")
    print(f"chi2         = {result['chi2']:.3f}")
    print(f"ndof         = {result['ndof']}")
    print(f"chi2/ndof    = {result['chi2_ndof']:.3f}")
    print(f"is_valid     = {result['is_valid']}")
    print(f"accurate_cov = {result['has_accurate_covar']}")

    result["params"] = {
        "lambda": (lambda_hat, lambda_err),
        "delta":  (delta_hat,  delta_err),
    }
    return result


def run_resolution_fit_and_print(E0, sigma, sigma_err):
    """
    Convenience wrapper: fit the resolution model and print a summary.

    This function calls :func:`fit_resolution`, prints the best-fit
    parameters and chi-square information, and attaches a ``"params"``
    entry to the returned dictionary for convenient downstream access.

    Parameters
    ----------
    E0 : array_like
        True energies :math:`E_{0,i}`.
    sigma : array_like
        Measured absolute resolutions.
    sigma_err : array_like
        Uncertainties on the resolutions.

    Returns
    -------
    result : dict
        Output of :func:`fit_resolution` with an additional key

        - ``"params"`` : dict with entries
          ``"a"``, ``"b"``, ``"c"`` mapped to (value, error).
    """
    result = fit_resolution(E0, sigma, sigma_err)
    m = result["minuit"]

    a_hat = m.values["a"]
    b_hat = m.values["b"]
    c_hat = m.values["c"]
    a_err = m.errors["a"]
    b_err = m.errors["b"]
    c_err = m.errors["c"]

    print("\n=== Resolution Fit Results ===")
    print(f"a            = {a_hat:.6f} ± {a_err:.6f}")
    print(f"b            = {b_hat:.6f} ± {b_err:.6f}")
    print(f"c            = {c_hat:.6f} ± {c_err:.6f}")
    print(f"chi2         = {result['chi2']:.3f}")
    print(f"ndof         = {result['ndof']}")
    print(f"chi2/ndof    = {result['chi2_ndof']:.3f}")
    print(f"is_valid     = {result['is_valid']}")
    print(f"accurate_cov = {result['has_accurate_covar']}")

    result["params"] = {
        "a": (a_hat, a_err),
        "b": (b_hat, b_err),
        "c": (c_hat, c_err),
    }
    return result


# =========================================================
# Plot helpers
# =========================================================

def plot_mean_and_sigma(
    E0_vals,
    mu_samp,
    mu_err,
    sigma_samp,
    sigma_err,
    mean_result,
    res_result,
):
    """
    Plot sample mean and standard deviation vs. E0 together with fitted models.

    The left panel shows the sample mean :math:`\\hat\\mu_{\\rm samp}` as a
    function of :math:`E_0` with error bars and the best-fit linear model.
    The right panel shows the sample standard deviation
    :math:`\\hat\\sigma_{\\rm samp}` with error bars and the best-fit
    resolution model :math:`\\sigma(E_0)`.

    Parameters
    ----------
    E0_vals : array_like
        True energies at which statistics were computed.
    mu_samp : array_like
        Sample means :math:`\\hat\\mu_{\\rm samp}(E_0)`.
    mu_err : array_like
        Uncertainties on the sample means.
    sigma_samp : array_like
        Sample standard deviations :math:`\\hat\\sigma_{\\rm samp}(E_0)`.
    sigma_err : array_like
        Uncertainties on the sample standard deviations.
    mean_result : dict
        Result dictionary from :func:`fit_mean` or
        :func:`run_mean_fit_and_print`. May contain a ``"params"`` key.
    res_result : dict
        Result dictionary from :func:`fit_resolution` or
        :func:`run_resolution_fit_and_print`. May contain a ``"params"`` key.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the two subplots.
    axes : ndarray of matplotlib.axes.Axes
        Array of axes with shape (2,): [0] for mean, [1] for sigma.
    """
    # --- Extract best-fit parameters (robust to having or not having "params") ---
    if "params" in mean_result:
        lambda_hat, lambda_err = mean_result["params"]["lambda"]
        delta_hat,  delta_err  = mean_result["params"]["delta"]
    else:
        m_mean = mean_result["minuit"]
        lambda_hat = m_mean.values["lambda_"]
        delta_hat  = m_mean.values["delta"]

    if "params" in res_result:
        a_hat, a_err = res_result["params"]["a"]
        b_hat, b_err = res_result["params"]["b"]
        c_hat, c_err = res_result["params"]["c"]
    else:
        m_res = res_result["minuit"]
        a_hat = m_res.values["a"]
        b_hat = m_res.values["b"]
        c_hat = m_res.values["c"]

    # --- Model predictions ---
    E0_vals = np.asarray(E0_vals)
    mu_samp = np.asarray(mu_samp)
    mu_err  = np.asarray(mu_err)
    sigma_samp = np.asarray(sigma_samp)
    sigma_err  = np.asarray(sigma_err)

    mu_pred    = mean_model(E0_vals, lambda_hat, delta_hat)
    sigma_pred = sigma_model(E0_vals, a_hat, b_hat, c_hat)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # --- Left panel: mean ---
    ax = axes[0]
    ax.errorbar(
        E0_vals, mu_samp, yerr=mu_err, fmt="o",
        label=r"$\hat\mu_{\rm samp}$"
    )
    ax.plot(
        E0_vals, mu_pred, "-",
        label=r"fit: $\lambda E_0 + \Delta$"
    )
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\mu_{\rm samp}$")
    ax.set_title("Sample mean vs $E_0$")
    ax.legend()

    # --- Right panel: sigma ---
    ax = axes[1]
    ax.errorbar(
        E0_vals, sigma_samp, yerr=sigma_err, fmt="o",
        label=r"$\hat\sigma_{\rm samp}$"
    )
    ax.plot(
        E0_vals, sigma_pred, "-",
        label="fit model"
    )
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\sigma_{\rm samp}$")
    ax.set_title("Sample std vs $E_0$")
    ax.legend()

    plt.tight_layout()
    plt.show()
    return fig, axes


def plot_mean_residual_and_fractional_resolution(
    E0_vals,
    mu_samp,
    mu_err,
    sigma_samp,
    sigma_err,
    mean_result,
    res_result,
):
    """
    Plot mean residual and fractional resolution with fitted trends.

    This diagnostic figure contains two panels:

    1. Left: mean residual
       :math:`\\hat\\mu_{\\rm samp} - E_0` vs. :math:`E_0` with the
       fitted bias curve :math:`\\mu(E_0) - E_0`.

    2. Right: fractional resolution
       :math:`\\hat\\sigma_{\\rm samp} / E_0` vs. :math:`E_0` with the
       fitted model :math:`R(E_0)`.

    Parameters
    ----------
    E0_vals : array_like
        True energies at which statistics were computed.
    mu_samp : array_like
        Sample means :math:`\\hat\\mu_{\\rm samp}(E_0)`.
    mu_err : array_like
        Uncertainties on the sample means.
    sigma_samp : array_like
        Sample standard deviations :math:`\\hat\\sigma_{\\rm samp}(E_0)`.
    sigma_err : array_like
        Uncertainties on the sample standard deviations.
    mean_result : dict
        Result dictionary from :func:`fit_mean` or
        :func:`run_mean_fit_and_print`.
    res_result : dict
        Result dictionary from :func:`fit_resolution` or
        :func:`run_resolution_fit_and_print`.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Figure containing the two subplots.
    axes : ndarray of matplotlib.axes.Axes
        Array of axes with shape (2,): [0] for mean residual, [1] for
        fractional resolution.
    """
    # --- Extract best-fit parameters ---
    if "params" in mean_result:
        lambda_hat, lambda_err = mean_result["params"]["lambda"]
        delta_hat,  delta_err  = mean_result["params"]["delta"]
    else:
        m_mean = mean_result["minuit"]
        lambda_hat = m_mean.values["lambda_"]
        delta_hat  = m_mean.values["delta"]

    if "params" in res_result:
        a_hat, a_err = res_result["params"]["a"]
        b_hat, b_err = res_result["params"]["b"]
        c_hat, c_err = res_result["params"]["c"]
    else:
        m_res = res_result["minuit"]
        a_hat = m_res.values["a"]
        b_hat = m_res.values["b"]
        c_hat = m_res.values["c"]

    E0_vals    = np.asarray(E0_vals)
    mu_samp    = np.asarray(mu_samp)
    mu_err     = np.asarray(mu_err)
    sigma_samp = np.asarray(sigma_samp)
    sigma_err  = np.asarray(sigma_err)

    mu_pred = mean_model(E0_vals, lambda_hat, delta_hat)
    R_pred  = resolution_R(E0_vals, a_hat, b_hat, c_hat)

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # --- Left panel: mean residual ---
    y_mean_data = mu_samp - E0_vals
    y_mean_err  = mu_err
    y_mean_fit  = mu_pred - E0_vals

    ax = axes[0]
    ax.errorbar(E0_vals, y_mean_data, yerr=y_mean_err, fmt="o",
                label=r"$\hat\mu_{\rm samp} - E_0$")
    ax.plot(E0_vals, y_mean_fit, "-", label="fitted trend")
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\mu_{\rm samp} - E_0$")
    ax.set_title(r"Mean residual vs $E_0$")
    ax.legend()

    # --- Right panel: fractional resolution ---
    y_res_data = sigma_samp / E0_vals
    y_res_err  = sigma_err / E0_vals
    y_res_fit  = R_pred

    ax = axes[1]
    ax.errorbar(E0_vals, y_res_data, yerr=y_res_err, fmt="o",
                label=r"$\hat\sigma_{\rm samp} / E_0$")
    ax.plot(E0_vals, y_res_fit, "-", label="fitted resolution")
    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(r"$\hat\sigma_{\rm samp} / E_0$")
    ax.set_title(r"Fractional resolution vs $E_0$")
    ax.legend()

    plt.tight_layout()
    plt.show()
    return fig, axes


# =========================================================
# Bootstrap tools
# =========================================================

def bootstrap_curves(
    m: Minuit,
    x: np.ndarray,
    model: Callable[..., np.ndarray],
    n_samples: int = 2000,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate bootstrap model curves from a Minuit fit and its covariance.

    This implements a parametric bootstrap (equivalently, Gaussian error
    propagation in parameter space) using the best-fit parameter vector
    and covariance matrix returned by :class:`iminuit.Minuit`.

    For each bootstrap sample, a new parameter vector is drawn from the
    multivariate normal distribution

    .. math::
        \\boldsymbol{\\theta}^{(k)} \\sim
        \\mathcal{N}(\\hat{\\boldsymbol{\\theta}}, \\mathbf{C}) ,

    where :math:`\\hat{\\boldsymbol{\\theta}}` is the best-fit parameter
    vector and :math:`\\mathbf{C}` is the covariance matrix. The model
    is then evaluated on the input grid :math:`x` using each sampled
    parameter vector.

    Parameters
    ----------
    m : Minuit
        Fitted :class:`iminuit.Minuit` object. Its ``values`` and
        ``covariance`` attributes are used as the mean and covariance of
        the multivariate normal in parameter space.
    x : ndarray
        Points at which the model will be evaluated.
    model : callable
        Model function with signature ``model(x, *theta)`` where
        ``theta`` is the parameter vector. Must be compatible with
        the parameter ordering in ``m.values``.
    n_samples : int, optional
        Number of bootstrap parameter draws (and thus model curves).
        Default is 2000.
    random_state : int or None, optional
        Seed for the random number generator. If ``None``, a fresh
        generator is used without a fixed seed.

    Returns
    -------
    y_central : ndarray, shape (len(x),)
        Model evaluated at the best-fit parameter values
        (the "central" or nominal curve).
    y_boot : ndarray, shape (n_samples, len(x))
        Array of bootstrap model curves. Each row corresponds to one
        bootstrap sample evaluated over all points in ``x``.

    Raises
    ------
    RuntimeError
        If the Minuit instance does not have a covariance matrix.
    """
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(random_state)

    if m.covariance is None:
        raise RuntimeError("Minuit has no covariance matrix; cannot do parametric bootstrap.")

    # 1. Draw parameter vectors from Minuit covariance matrix
    pars_samples = rng.multivariate_normal(
        mean=np.array(m.values),
        cov=np.array(m.covariance),
        size=n_samples,
    )

    # 2. Central curve (best-fit parameters)
    y_central = model(x, *m.values)

    # 3. All bootstrap curves
    y_boot = np.array([model(x, *pars) for pars in pars_samples])

    return y_central, y_boot


def plot_percentile_band(
    ax,
    x: np.ndarray,
    y_central: np.ndarray,
    y_boot: np.ndarray,
    lower: float = 16.0,
    upper: float = 84.0,
    band_kwargs: dict | None = None,
    line_kwargs: dict | None = None,
):
    """
    Plot a central curve with a percentile-based bootstrap band.

    The band is defined pointwise using the empirical percentiles of the
    bootstrap distribution:

    .. math::
        y_{\\rm lower}(x_j) &= P_{\\rm lower}(\\{y^{(k)}(x_j)\\}) ,\\\\
        y_{\\rm upper}(x_j) &= P_{\\rm upper}(\\{y^{(k)}(x_j)\\}) ,

    where :math:`P_p` denotes the :math:`p`-th percentile. For example,
    choosing ``lower=16`` and ``upper=84`` approximates a 68% central
    interval, analogous to a one-sigma band for a Gaussian distribution.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes object on which to draw the band and line.
    x : ndarray
        x-coordinates of the curve.
    y_central : ndarray
        Central (best-fit) model values at each x.
    y_boot : ndarray
        Bootstrap model values with shape (n_samples, len(x)).
    lower : float, optional
        Lower percentile for the band. Default is 16.
    upper : float, optional
        Upper percentile for the band. Default is 84.
    band_kwargs : dict or None, optional
        Keyword arguments forwarded to :meth:`Axes.fill_between` for the
        percentile band (e.g. ``alpha``, ``color``, ``label``).
        If ``None``, a default semi-transparent band with a label is used.
    line_kwargs : dict or None, optional
        Keyword arguments forwarded to :meth:`Axes.plot` for the central
        curve. If ``None``, a default label is used.

    Returns
    -------
    None
        The function modifies ``ax`` in place.
    """
    x = np.asarray(x)
    y_central = np.asarray(y_central)
    y_boot = np.asarray(y_boot)

    if band_kwargs is None:
        band_kwargs = dict(alpha=0.3, label="Bootstrap percentile band")
    if line_kwargs is None:
        line_kwargs = dict(label="Fit (central)")

    y_lower = np.percentile(y_boot, lower, axis=0)
    y_upper = np.percentile(y_boot, upper, axis=0)

    ax.fill_between(x, y_lower, y_upper, **band_kwargs)
    ax.plot(x, y_central, **line_kwargs)


def plot_std_band(
    ax,
    x: np.ndarray,
    y_central: np.ndarray,
    y_boot: np.ndarray,
    band_kwargs: dict | None = None,
    line_kwargs: dict | None = None,
):
    """
    Plot a central curve with a standard-deviation bootstrap band (±1σ).

    The band is defined pointwise by the sample standard deviation of
    the bootstrap ensemble:

    .. math::
        y_{\\rm lower}(x_j) &= \\bar{y}(x_j) - s(x_j) ,\\\\
        y_{\\rm upper}(x_j) &= \\bar{y}(x_j) + s(x_j) ,

    where :math:`\\bar{y}(x_j)` is the central value and :math:`s(x_j)`
    is the sample standard deviation of :math:`\\{y^{(k)}(x_j)\\}`.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes object on which to draw the band and line.
    x : ndarray
        x-coordinates of the curve.
    y_central : ndarray
        Central (best-fit) model values at each x.
    y_boot : ndarray
        Bootstrap model values with shape (n_samples, len(x)).
    band_kwargs : dict or None, optional
        Keyword arguments forwarded to :meth:`Axes.fill_between` for the
        ±1σ band. If ``None``, a default semi-transparent band with a
        sensible label is used.
    line_kwargs : dict or None, optional
        Keyword arguments forwarded to :meth:`Axes.plot` for the central
        curve. If ``None``, a default label is used.

    Returns
    -------
    None
        The function modifies ``ax`` in place.
    """
    x = np.asarray(x)
    y_central = np.asarray(y_central)
    y_boot = np.asarray(y_boot)

    if band_kwargs is None:
        band_kwargs = dict(alpha=0.3, label=r"Bootstrap $\pm 1\sigma$")
    if line_kwargs is None:
        line_kwargs = dict(label="Fit (central)")

    y_err = np.std(y_boot, axis=0)

    ax.fill_between(x, y_central - y_err, y_central + y_err, **band_kwargs)
    ax.plot(x, y_central, **line_kwargs)


def plot_fit_trends(
    ax_mean,
    ax_res,
    E0_vals: np.ndarray,
    mu_samp: np.ndarray,
    mu_err: np.ndarray,
    sigma_samp: np.ndarray,
    sigma_err: np.ndarray,
    m_mean: Minuit,
    m_res: Minuit,
    method: str = "std",
):
    """
    Plot mean bias and relative resolution with fitted curves and
    bootstrap uncertainty bands.

    This is a high-level helper that produces two diagnostic plots:

    1. On ``ax_mean``: the mean bias
       :math:`\\hat\\mu_{\\rm samp} - E_0` vs :math:`E_0`,
       together with a bootstrap band for the fitted mean-bias model.

    2. On ``ax_res``: the relative resolution
       :math:`\\hat\\sigma_{\\rm samp} / E_0` vs :math:`E_0`,
       together with a bootstrap band for the fitted fractional
       resolution model :math:`R(E_0)`.

    The uncertainty band can be constructed either in terms of the
    standard deviation of the bootstrap ensemble (``method="std"``)
    or using percentile intervals (``method="percentile"``).

    Parameters
    ----------
    ax_mean : matplotlib.axes.Axes
        Axes for the mean bias plot.
    ax_res : matplotlib.axes.Axes
        Axes for the relative resolution plot.
    E0_vals : ndarray
        True energies at which the sample statistics were computed.
    mu_samp : ndarray
        Sample means :math:`\\hat\\mu_{\\rm samp}(E_0)`.
    mu_err : ndarray
        Uncertainties on the sample means.
    sigma_samp : ndarray
        Sample standard deviations :math:`\\hat\\sigma_{\\rm samp}(E_0)`.
    sigma_err : ndarray
        Uncertainties on the sample standard deviations.
    m_mean : Minuit
        Minuit object corresponding to the mean fit
        (i.e. minimisation of :func:`chi2_mean`).
    m_res : Minuit
        Minuit object corresponding to the resolution fit
        (i.e. minimisation of :func:`chi2_resolution`).
    method : {"std", "percentile"}, optional
        Type of bootstrap band to draw:

        * ``"std"`` – use ±1 standard deviation of the bootstrap
          ensemble (see :func:`plot_std_band`).
        * ``"percentile"`` – use percentile-based bands (see
          :func:`plot_percentile_band`).

        Default is ``"std"``.

    Returns
    -------
    None
        The function modifies ``ax_mean`` and ``ax_res`` in place.
    """
    if method == "std":
        plot_band = plot_std_band
        method_label = r"$\pm 1\sigma$ bootstrap band"

    elif method == "percentile":
        plot_band = plot_percentile_band
        method_label = r"bootstrap percentile band"

    else:
        raise ValueError("method must be 'std' or 'percentile'")

    E0_vals    = np.asarray(E0_vals)
    mu_samp    = np.asarray(mu_samp)
    mu_err     = np.asarray(mu_err)
    sigma_samp = np.asarray(sigma_samp)
    sigma_err  = np.asarray(sigma_err)

    # Smooth grid in E0 for fitted curves
    E0_fine = np.linspace(E0_vals.min(), E0_vals.max(), 300)

    # ====================================================
    # 1) Mean bias: mu_samp - E0
    # ====================================================
    ax_mean.errorbar(
        E0_vals,
        mu_samp - E0_vals,
        yerr=mu_err,
        fmt="o",
        capsize=3,
        label="Samples",
    )

    y_central_bias, y_boot_bias = bootstrap_curves(
        m_mean,
        E0_fine,
        mean_bias_model,
        n_samples=2000,
        random_state=42,
    )

    plot_band(ax_mean, E0_fine, y_central_bias, y_boot_bias)

    ax_mean.set_xlabel(r"$E_0$")
    ax_mean.set_ylabel(r"$\hat{\mu}_{\mathrm{samp}} - E_0$")
    ax_mean.set_title(
        rf"Mean residual vs $E_0$ with {method_label}"
    )
    ax_mean.legend()

    # ====================================================
    # 2) Relative resolution: sigma_samp / E0
    # ====================================================
    ax_res.errorbar(
        E0_vals,
        sigma_samp / E0_vals,
        yerr=sigma_err / E0_vals,
        fmt="o",
        capsize=3,
        label="Samples",
    )

    y_central_res, y_boot_res = bootstrap_curves(
        m_res,
        E0_fine,
        resolution_R,
        n_samples=2000,
        random_state=123,
    )

    plot_band(ax_res, E0_fine, y_central_res, y_boot_res)

    ax_res.set_xlabel(r"$E_0$")
    ax_res.set_ylabel(r"$\hat{\sigma}_{\mathrm{samp}}/E_0$")
    ax_res.set_title(
        rf"Fractional resolution vs $E_0$ with {method_label}"
    )
    ax_res.legend()


# =========================================================
# Bootstrap skewness diagnostics
# =========================================================

def column_skewness(y_boot: np.ndarray) -> np.ndarray:
    """
    Compute the sample skewness of each bootstrap distribution.

    Given a bootstrap matrix ``y_boot`` of shape (n_samples, n_x), where each
    column corresponds to the bootstrap distribution of the model prediction
    at a given x-value, this function computes the sample skewness for every
    x position:

        skew = E[(Y - mean)^3] / std^3

    Parameters
    ----------
    y_boot : ndarray of shape (n_samples, n_x)
        Bootstrap evaluations of the model. Each column contains the sampled
        model values at a single x-point.

    Returns
    -------
    skew : ndarray of shape (n_x,)
        The sample skewness for each x-point. ``nan`` is returned for 
        columns where the bootstrap distribution has zero variance.
    """
    y = np.asarray(y_boot)
    mean = np.mean(y, axis=0)
    std  = np.std(y, axis=0, ddof=1)

    # Avoid division by zero: replace zero std with NaN
    std_safe = np.where(std == 0, np.nan, std)

    m3 = np.mean((y - mean)**3, axis=0)
    skew = m3 / (std_safe**3)
    return skew


def plot_bootstrap_skewness(
    x: np.ndarray,
    y_boot: np.ndarray,
    title: str = r"Bootstrap skewness vs $E_0$",
    ylabel: str = "Skewness of bootstrap distribution",
):
    """
    Compute and plot the bootstrap skewness for each x-value.

    This function evaluates the skewness of the bootstrap distribution at each
    x-point (typically the fine grid used for plotting uncertainty bands),
    and visualizes the result as a function of x. It additionally prints the
    maximum and mean absolute skewness, which are useful diagnostics to assess
    if the Gaussian approximation implied by the covariance matrix is valid.

    Parameters
    ----------
    x : ndarray of shape (n_x,)
        The x-values corresponding to the bootstrap samples (e.g. E0_fine).
    y_boot : ndarray of shape (n_samples, n_x)
        Bootstrap samples of the model evaluated at each x-point.
    title : str, optional
        Title for the plot.
    ylabel : str, optional
        Label for the y-axis.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure.
    ax : matplotlib.axes.Axes
        The axis containing the skewness plot.
    skew : ndarray of shape (n_x,)
        The sample skewness values for each x-point.
    """
    x = np.asarray(x)
    skew = column_skewness(y_boot)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, skew, marker="o", ms=3)
    ax.axhline(0, color="k", linestyle="--")

    ax.set_xlabel(r"$E_0$")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    plt.tight_layout()

    # Print diagnostics (useful in solution.py as well)
    print("max |skew|  =", np.nanmax(np.abs(skew)))
    print("mean |skew| =", np.nanmean(np.abs(skew)))

    return fig, ax, skew
