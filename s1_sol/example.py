"""Dummy functionality of s1_sol"""

import numpy as np
import matplotlib.pyplot as plt
import json
import requests


def hello_world():
    """A function to print the Hello World message"""

    print("Hello world!")


def make_me_a_plot(size, bins=50):
    """
    A a function to demonstrate making a plot

    Parameters
    ----------
    size : int
        Size of random sample to produce
    bins : int, optional
        Number of bins for the plotted histogram

    Returns
    -------
    fig, ax
        The matplotlib Figure and Axes
    """

    x = np.random.normal(size=size)

    fig, ax = plt.subplots()
    ax.hist(x, bins=bins)

    return fig, ax


def make_results_json(filename):
    """
    Make an example of the results.json output file

    Parameters
    ----------
    filename : str
        Path to save the file to

    """

    ex_dict = {
        "sample_ests": {
            "values": {
                "lb": np.nan,  # estimated value of lambda
                "dE": np.nan,  # estimated value of deltaE
                "a": np.nan,  # estimated value of a
                "b": np.nan,  # estimated value of b
                "c": np.nan,  # estimated value of c
            },
            "errors": {
                "lb": np.nan,  # estimated error of lambda
                "dE": np.nan,  # estimated error of deltaE
                "a": np.nan,  # estimated error of a
                "b": np.nan,  # estimated error of b
                "c": np.nan,  # estimated error of c
            },
        },
        "individual_fits": {
            "values": {
                "lb": np.nan,  # estimated value of lambda
                "dE": np.nan,  # estimated value of deltaE
                "a": np.nan,  # estimated value of a
                "b": np.nan,  # estimated value of b
                "c": np.nan,  # estimated value of c
            },
            "errors": {
                "lb": np.nan,  # estimated error of lambda
                "dE": np.nan,  # estimated error of deltaE
                "a": np.nan,  # estimated error of a
                "b": np.nan,  # estimated error of b
                "c": np.nan,  # estimated error of c
            },
        },
        "simultaneous_fit": {
            "values": {
                "lb": np.nan,  # estimated value of lambda
                "dE": np.nan,  # estimated value of deltaE
                "a": np.nan,  # estimated value of a
                "b": np.nan,  # estimated value of b
                "c": np.nan,  # estimated value of c
            },
            "errors": {
                "lb": np.nan,  # estimated error of lambda
                "dE": np.nan,  # estimated error of deltaE
                "a": np.nan,  # estimated error of a
                "b": np.nan,  # estimated error of b
                "c": np.nan,  # estimated error of c
            },
        },
    }
    with open(filename, "w") as f:
        json.dump(ex_dict, f, indent=4)

def params_from_minuit(m, names):
    """
    Extract parameter values and (profile) errors from an iminuit.Minuit object.

    This is a low-level helper that converts Minuit's internal parameter
    containers into plain Python dictionaries with float values, suitable
    for JSON serialization or further processing.

    Parameters
    ----------
    m : iminuit.Minuit
        A fitted Minuit object after successful minimization.
    names : list[str]
        List of parameter names to extract from the Minuit object.
        Each name must correspond to a valid entry in ``m.values`` and
        ``m.errors``.

    Returns
    -------
    values : dict[str, float]
        Dictionary mapping parameter names to their fitted values.
    errors : dict[str, float]
        Dictionary mapping parameter names to their estimated 1σ uncertainties,
        as reported by Minuit (profile likelihood errors).

    Notes
    -----
    - The returned errors correspond to Minuit's *profile* errors, i.e.
      the parameter variation that increases the objective function by
      ``errordef`` (ΔNLL = 0.5 for negative log-likelihood).
    - All values are explicitly cast to ``float`` to ensure JSON compatibility.
    """
    values = {k: float(m.values[k]) for k in names}
    errors = {k: float(m.errors[k]) for k in names}
    return values, errors

def combine_mean_res(m_mean, m_res):
    """
    Combine results from separate mean and resolution fits into a single
    results dictionary.

    This function is used for:
    - ``sample_ests``: fits performed on sample-level estimators
    - ``individual_fits``: fits performed on per-E0 individual estimates

    The parameters are mapped to the standardized JSON output format:
        lambda_ → lb
        delta   → dE

    Parameters
    ----------
    m_mean : iminuit.Minuit
        Minuit object from the mean response fit, with parameters
        ``lambda_`` and ``delta``.
    m_res : iminuit.Minuit
        Minuit object from the resolution fit, with parameters
        ``a``, ``b``, and ``c``.

    Returns
    -------
    result : dict
        Dictionary with the structure:
        ::
            {
                "values": {
                    "lb": float,
                    "dE": float,
                    "a":  float,
                    "b":  float,
                    "c":  float,
                },
                "errors": {
                    "lb": float,
                    "dE": float,
                    "a":  float,
                    "b":  float,
                    "c":  float,
                }
            }

    Notes
    -----
    - The returned structure matches exactly the format required by
      ``results.json``.
    - Errors are Minuit profile errors (1σ), not bootstrap uncertainties.
    """
    mean_vals, mean_errs = params_from_minuit(m_mean, ["lambda_", "delta"])
    res_vals,  res_errs  = params_from_minuit(m_res,  ["a", "b", "c"])

    values = {
        "lb": mean_vals["lambda_"],
        "dE": mean_vals["delta"],
        "a":  res_vals["a"],
        "b":  res_vals["b"],
        "c":  res_vals["c"],
    }
    errors = {
        "lb": mean_errs["lambda_"],
        "dE": mean_errs["delta"],
        "a":  res_errs["a"],
        "b":  res_errs["b"],
        "c":  res_errs["c"],
    }
    return {"values": values, "errors": errors}

def from_simultaneous(m):
    """
    Extract parameters from a simultaneous Minuit fit and format them
    for ``results.json``.

    This function handles the case where all parameters are fitted
    simultaneously in a single likelihood:
        (lambda_, delta, a, b, c)

    The internal Minuit parameter names are mapped to the standardized
    JSON output keys:
        lambda_ → lb
        delta   → dE

    Parameters
    ----------
    m : iminuit.Minuit
        Minuit object from the simultaneous fit, containing parameters
        ``lambda_``, ``delta``, ``a``, ``b``, and ``c``.

    Returns
    -------
    result : dict
        Dictionary with the structure:
        ::
            {
                "values": {
                    "lb": float,
                    "dE": float,
                    "a":  float,
                    "b":  float,
                    "c":  float,
                },
                "errors": {
                    "lb": float,
                    "dE": float,
                    "a":  float,
                    "b":  float,
                    "c":  float,
                }
            }

    Notes
    -----
    - Errors correspond to Minuit profile errors (ΔNLL = 0.5).
    - The output format is identical to that produced by
      ``combine_mean_res`` and is suitable for direct JSON serialization.
    """
    vals, errs = params_from_minuit(
        m, ["lambda_", "delta", "a", "b", "c"]
    )

    values = {
        "lb": vals["lambda_"],
        "dE": vals["delta"],
        "a":  vals["a"],
        "b":  vals["b"],
        "c":  vals["c"],
    }
    errors = {
        "lb": errs["lambda_"],
        "dE": errs["delta"],
        "a":  errs["a"],
        "b":  errs["b"],
        "c":  errs["c"],
    }
    return {"values": values, "errors": errors}
