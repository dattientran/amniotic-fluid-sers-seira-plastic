"""Loading, preprocessing and scoring of the SERS and SEIRA spectra."""

from pathlib import Path

import numpy as np
import pandas as pd
from BaselineRemoval import BaselineRemoval
from pybaselines.whittaker import airpls
from scipy.signal import find_peaks, peak_prominences, peak_widths, savgol_filter
from scipy.spatial.distance import cdist
from scipy.stats import false_discovery_control

DATA = Path(__file__).parent / "spectra"
POLYMERS = ["PMMA", "Nylon 6", "PET", "PE", "PS", "PSU", "PSAN", "PANB", "PLA"]
REFERENCE = "600"
SAMPLES = ["609", "611", "612", "613", "615"]
SERS_GRID = np.arange(400, 3201, 2)
SEIRA_GRID = np.arange(600, 3997, 2)
PE_GRID = np.arange(700, 3997, 2)
SEED = 20260902


def read(name):
    table = pd.read_csv(DATA / name)
    return table.iloc[:, 0].to_numpy(), table.iloc[:, 1:].to_numpy().T


def preprocess_sers(x, y):
    keep = np.isfinite(y)
    y = np.interp(SERS_GRID, x[keep], y[keep])

    # remove spikes (Whitaker-Hayes)
    d2 = np.diff(y, n=2)
    d2 = np.r_[d2[0], d2, d2[-1]]
    deviation = d2 - np.median(d2)
    spikes = np.abs(0.6745 * deviation / np.median(np.abs(deviation))) > 7
    cleaned = y.copy()
    for i in np.flatnonzero(spikes):
        window = slice(max(i - 3, 0), i + 4)
        neighbors = y[window][~spikes[window]]
        if neighbors.size:
            cleaned[i] = neighbors.mean()

    y = savgol_filter(cleaned, 5, 3)
    y = BaselineRemoval(y).ZhangFit(lambda_=100, porder=1, repitition=15)
    y = y - np.median([np.median(chunk) for chunk in np.array_split(y, 50)])
    y[(SERS_GRID >= 2000) & (SERS_GRID <= 2300)] = 0  # thiocyanate band
    return y / np.linalg.norm(y)


def preprocess_ir(x, y, grid):
    y = np.interp(grid, x, y)
    baseline, _ = airpls(y, lam=1e6)
    return savgol_filter(y - baseline, 7, 3)


def load_sers(name):
    x, spectra = read(name)
    return np.array([preprocess_sers(x, y) for y in spectra])


def load_seira(name, grid=SEIRA_GRID):
    x, spectra = read(name)
    spectra = np.array([preprocess_ir(x, y, grid) for y in spectra])
    return spectra / np.percentile(np.abs(spectra), 95, axis=1, keepdims=True)


def characteristic_peaks(grid, y, infrared=False):
    """CaPE: positions and relative heights of the 20 most prominent peaks."""
    scaled = (y - y.min()) / np.ptp(y)
    peaks, _ = find_peaks(scaled, prominence=0.03)
    if infrared:
        width = 2 * peak_widths(scaled, peaks, rel_height=0.5)[0]  # cm-1
        peaks = peaks[(width >= 2) & (width <= 150)]
    prominence = peak_prominences(scaled, peaks)[0]
    peaks = np.sort(peaks[np.argsort(prominence)[::-1][:20]])
    height = y[peaks]
    if infrared:
        height = (height - height.min()) / np.ptp(height)
    else:
        height = height / np.abs(height).max()
    return grid[peaks], height


def raman_references():
    spectra = {p: load_sers(f"raman_references/{p}.csv")[0] for p in POLYMERS}
    peaks = {p: characteristic_peaks(SERS_GRID, spectra[p]) for p in POLYMERS}
    return spectra, peaks


def ftir_references():
    spectra = {}
    for p in POLYMERS:
        x, y = read(f"ftir_references/{p}.csv")
        y = preprocess_ir(x, y[0], SEIRA_GRID)
        spectra[p] = (y - y.min()) / np.ptp(y)
    peaks = {p: characteristic_peaks(SEIRA_GRID, spectra[p], infrared=True) for p in POLYMERS}
    return spectra, peaks


def capsim(spectra, grid, positions, heights):
    """CaPSim: correlation between the CP heights and the maximum of each spectrum
    within 16 cm-1 of each CP."""
    centers = np.rint((positions - grid[0]) / 2).astype(int)  # grid step of 2 cm-1
    pooled = np.column_stack([spectra[:, max(i - 8, 0):i + 9].max(axis=1) for i in centers])
    pooled = pooled - pooled.mean(axis=1, keepdims=True)
    template = heights - heights.mean()
    return pooled @ template / (np.linalg.norm(pooled, axis=1) * np.linalg.norm(template))


def score_library(spectra, grid, peaks):
    return np.column_stack([capsim(spectra, grid, *peaks[p]) for p in POLYMERS])


def welch_t(a, b):
    se = np.sqrt(a.var(axis=-1, ddof=1) / a.shape[-1] + b.var(axis=-1, ddof=1) / b.shape[-1])
    return (b.mean(axis=-1) - a.mean(axis=-1)) / se


def permutation_p(reference, sample, rng, n=10000):
    """One-sided permutation test: is the Welch t of sample vs reference larger than by chance?"""
    k = len(reference)
    pooled = np.r_[reference, sample]
    shuffled = np.array([rng.permutation(pooled) for _ in range(n)])
    null = welch_t(shuffled[:, :k], shuffled[:, k:])
    return (1 + np.sum(null >= welch_t(reference, sample))) / (n + 1)


def screen(reference, sample, rng, n):
    """P and q for the nine polymers, from the same n label shuffles."""
    k = len(reference)
    pooled = np.vstack([reference, sample])
    order = rng.permuted(np.tile(np.arange(len(pooled)), (n, 1)), axis=1)
    shuffled = pooled.T[:, order]
    null = welch_t(shuffled[..., :k], shuffled[..., k:])
    observed = welch_t(reference.T, sample.T)
    p = (1 + (null >= observed[:, None]).sum(axis=1)) / (n + 1)
    return p, false_discovery_control(p)


def medoid(spectra, window=None):
    x = spectra if window is None else spectra[:, window]
    return spectra[cdist(x, x).sum(axis=1).argmin()]
