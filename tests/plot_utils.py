import json
import os
import platform
import sys
from datetime import datetime, timezone

import numpy as np
import scipy
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_ROOT = os.path.join(os.path.dirname(__file__), "outputs")


def apply_paper_style():
    """Apply coherent Computer Modern serif and LaTeX-style mathtext rcParams."""
    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["cmr10", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def get_plot_path(category, filename):
    """Return a path under tests/outputs/<category>/<filename>, creating directories."""
    folder = os.path.join(OUTPUT_ROOT, category)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, filename)


def save_fig(fig, category, filename, dpi=300):
    """Save figure tightly and close it, returning the output path."""
    path = get_plot_path(category, filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    assert os.path.exists(path) and os.path.getsize(path) > 0
    return path


def _hist2d_levels(H, fractions=(0.393, 0.865)):
    """Density thresholds enclosing the given probability fractions (1-sigma, 2-sigma in 2D)."""
    flat = np.sort(H.ravel())[::-1]
    cum = np.cumsum(flat)
    if cum[-1] <= 0:
        return None
    cum /= cum[-1]
    levels = [flat[min(np.searchsorted(cum, f), len(flat) - 1)] for f in sorted(fractions, reverse=True)]
    levels = np.unique(levels)
    return levels if len(levels) > 0 and levels[-1] > 0 else None


def corner_plot(
    samples,
    labels=None,
    truths=None,
    reference=None,
    ranges=None,
    bins=30,
    title=None,
    sample_label="BASILAR",
    reference_label="Reference",
    fig=None,
    subplot_spec=None,
    max_scatter=3000,
):
    """
    Draw a corner plot of posterior samples: 1D marginal histograms on the diagonal
    and 2D scatter + 39%/86% credible contours below it.

    Parameters:
        samples (array-like): Posterior samples of shape (M, D) or (M,).
        labels (list of str, optional): Parameter labels.
        truths (array-like, optional): True values, drawn as lines/markers.
        reference (array-like, optional): Reference samples (e.g. exact i.i.d. draws)
            overlaid as step histograms and dashed contours.
        ranges (list of (lo, hi), optional): Axis ranges per parameter.
        fig, subplot_spec (optional): Draw inside an existing figure region.

    Returns:
        matplotlib.figure.Figure
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 1:
        samples = samples[:, None]
    n, dim = samples.shape
    if reference is not None:
        reference = np.asarray(reference, dtype=float)
        if reference.ndim == 1:
            reference = reference[:, None]
    if labels is None:
        labels = [f"$\\theta_{{{i}}}$" for i in range(dim)]
    if truths is not None:
        truths = np.asarray(truths, dtype=float).ravel()
    if ranges is None:
        pooled = samples if reference is None else np.vstack([samples, reference])
        lo, hi = np.percentile(pooled, [0.5, 99.5], axis=0)
        if truths is not None:
            lo = np.minimum(lo, truths)
            hi = np.maximum(hi, truths)
        pad = 0.05 * np.where(hi > lo, hi - lo, 1.0)
        ranges = list(zip(lo - pad, hi + pad))

    if fig is None:
        size = max(3.0, 1.9 * dim)
        fig = plt.figure(figsize=(size, size))
    gs = (
        subplot_spec.subgridspec(dim, dim, hspace=0.06, wspace=0.06)
        if subplot_spec is not None
        else fig.add_gridspec(dim, dim, hspace=0.06, wspace=0.06,
                              left=0.08, right=0.98, bottom=0.08, top=0.93)
    )

    rng = np.random.default_rng(0)
    scatter_idx = rng.choice(n, size=min(max_scatter, n), replace=False)
    color, ref_color, truth_color = "#1f77b4", "#ff7f0e", "#d62728"
    tick_size = 6 if dim > 6 else 7
    label_size = 8 if dim > 6 else 9

    for i in range(dim):
        for j in range(i + 1):
            ax = fig.add_subplot(gs[i, j])
            xr = ranges[j]
            if i == j:
                edges = np.linspace(xr[0], xr[1], bins + 1)
                ax.hist(samples[:, i], bins=edges, density=True, color=color, alpha=0.55,
                        label=sample_label)
                if reference is not None:
                    ax.hist(reference[:, i], bins=edges, density=True, histtype="step",
                            color=ref_color, lw=1.4, label=reference_label)
                q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])
                for q in (q16, q50, q84):
                    ax.axvline(q, color=color, ls=":", lw=0.9)
                if truths is not None:
                    ax.axvline(truths[i], color=truth_color, lw=1.3)
                ax.set_yticks([])
                ax.set_title(
                    f"{labels[i]} = {q50:.3g}$^{{+{q84 - q50:.2g}}}_{{-{q50 - q16:.2g}}}$",
                    fontsize=label_size - 1,
                )
                if i == 0 and (reference is not None) and dim > 1:
                    ax.legend(fontsize=6, loc="upper right", frameon=False)
            else:
                yr = ranges[i]
                ax.scatter(samples[scatter_idx, j], samples[scatter_idx, i], s=1.5,
                           alpha=0.15, color=color, rasterized=True)
                for data, c, ls in ((samples, color, "-"), (reference, ref_color, "--")):
                    if data is None:
                        continue
                    H, xe, ye = np.histogram2d(data[:, j], data[:, i],
                                               bins=max(int(bins // 1.5), 5), range=[xr, yr])
                    levels = _hist2d_levels(H)
                    if levels is not None and H.max() > levels[-1]:
                        xc = 0.5 * (xe[1:] + xe[:-1])
                        yc = 0.5 * (ye[1:] + ye[:-1])
                        try:
                            ax.contour(xc, yc, H.T, levels=np.append(levels, H.max()),
                                       colors=c, linewidths=0.9, linestyles=ls)
                        except ValueError:
                            pass
                if truths is not None:
                    ax.axvline(truths[j], color=truth_color, lw=0.8)
                    ax.axhline(truths[i], color=truth_color, lw=0.8)
                    ax.plot(truths[j], truths[i], "s", color=truth_color, ms=2.5)
                ax.set_ylim(yr)
            ax.set_xlim(xr)
            ax.tick_params(labelsize=tick_size)
            if i == dim - 1:
                ax.set_xlabel(labels[j], fontsize=label_size)
                for lab in ax.get_xticklabels():
                    lab.set_rotation(45)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(labels[i], fontsize=label_size)
            elif j > 0 or i == 0:
                ax.set_yticklabels([])

    if title is not None and subplot_spec is None:
        fig.suptitle(title, fontweight="bold", y=0.995)
    return fig


def get_environment_metadata():
    """Return reproducible runtime and hardware metadata for benchmark JSONs."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z",
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "matplotlib_version": matplotlib.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if not np.isfinite(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json_summary(category, filename, payload, merge_key=None):
    """
    Save a structured scientific summary JSON under tests/outputs/<category>/<filename>.
    If `merge_key` is given, merges `payload` into `data['benchmarks'][merge_key]`
    so individual pytest runs accumulate cleanly without overwriting sibling benchmarks.
    """
    path = get_plot_path(category, filename)
    if merge_key is not None:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                existing = {}
        else:
            existing = {}
        if not isinstance(existing, dict):
            existing = {}
        existing["environment"] = get_environment_metadata()
        benchmarks = existing.get("benchmarks", {})
        if not isinstance(benchmarks, dict):
            benchmarks = {}
        benchmarks[merge_key] = payload
        existing["benchmarks"] = benchmarks
        out = existing
    else:
        out = {"environment": get_environment_metadata(), **payload}

    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=_json_default)
    assert os.path.exists(path) and os.path.getsize(path) > 0
    return path
