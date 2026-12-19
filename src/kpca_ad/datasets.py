"""Benchmark datasets of Table 2 (IDA / libSVM / UCI).

Raw files are cached in ``data/raw``. If a file is missing it is downloaded
(urllib first, then ``curl`` as a fallback for proxies with TLS inspection).
Each dataset is min-max scaled to [0, 1] per feature (the banana toy example
draws its anomalies uniformly on [0, 1]^2, see Sect. 5.1).
"""

import bz2
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

LIBSVM = "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/"
URLS = {
    "banana.csv": "https://raw.githubusercontent.com/gohsyi/PeerLoss/master/uci/banana.csv",
    "diabetes": LIBSVM + "binary/diabetes",
    "new-thyroid.data": "https://archive.ics.uci.edu/ml/machine-learning-databases/thyroid-disease/new-thyroid.data",
    "mushrooms": LIBSVM + "binary/mushrooms",
    "sonar_scale": LIBSVM + "binary/sonar_scale",
    "usps.bz2": LIBSVM + "multiclass/usps.bz2",
    "usps.t.bz2": LIBSVM + "multiclass/usps.t.bz2",
}


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray  # 0 = nominal, 1 = anomaly

    @property
    def n_nominal(self):
        return int((self.y == 0).sum())

    @property
    def n_anomaly(self):
        return int((self.y == 1).sum())


def _download(fname):
    path = DATA_DIR / fname
    if path.exists():
        return path
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    url = URLS[fname]
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    except Exception:
        curl = shutil.which("curl") or shutil.which("curl.exe")
        if curl is None:
            raise
        subprocess.run([curl, "-sSLf", "--ssl-no-revoke", "-o", str(path), url], check=True)
    return path


def _read_libsvm(lines, n_features):
    labels, rows = [], []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        labels.append(parts[0])
        row = np.zeros(n_features)
        for tok in parts[1:]:
            idx, val = tok.split(":")
            row[int(idx) - 1] = float(val)
        rows.append(row)
    return np.vstack(rows), np.asarray(labels)


def _minmax(X):
    lo, hi = X.min(0), X.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (X - lo) / span


def _make(name, X, labels, nominal_count):
    """Nominal class = the class whose size matches Table 2; all other classes are anomalies."""
    values, counts = np.unique(labels, return_counts=True)
    match = values[counts == nominal_count]
    if len(match) != 1:
        raise ValueError(f"{name}: no unique class with {nominal_count} samples ({dict(zip(values, counts))})")
    y = (labels != match[0]).astype(int)
    return Dataset(name, _minmax(X.astype(float)), y)


def load_banana():
    raw = np.loadtxt(_download("banana.csv"), delimiter=",", skiprows=1)
    return _make("banana", raw[:, :2], raw[:, 2], 2924)


def load_diabetes():
    X, lab = _read_libsvm(_download("diabetes").read_text().splitlines(), 8)
    return _make("diabetes", X, lab, 500)


def load_thyroid():
    raw = np.loadtxt(_download("new-thyroid.data"), delimiter=",")
    return _make("thyroid", raw[:, 1:], raw[:, 0], 150)


def load_mushroom():
    X, lab = _read_libsvm(_download("mushrooms").read_text().splitlines(), 112)
    return _make("mushroom", X, lab, 3916)


def load_sonar():
    X, lab = _read_libsvm(_download("sonar_scale").read_text().splitlines(), 60)
    return _make("sonar", X, lab, 111)


def load_usps():
    lines = []
    for f in ("usps.bz2", "usps.t.bz2"):
        with bz2.open(_download(f), "rt") as fh:
            lines += fh.read().splitlines()
    X, lab = _read_libsvm(lines, 256)
    return _make("usps", X, lab, 1553)


LOADERS = {
    "banana": load_banana,
    "diabetes": load_diabetes,
    "thyroid": load_thyroid,
    "mushroom": load_mushroom,
    "sonar": load_sonar,
    "usps": load_usps,
}

# Training-set sizes evaluated in Tables 4-6 (n = 500 only when enough nominal points).
TRAIN_SIZES = {
    "banana": (50, 100, 500),
    "diabetes": (50, 100),
    "thyroid": (50, 100),
    "mushroom": (50, 100, 500),
    "sonar": (50, 100),
    "usps": (50, 100, 500),
}


def load(name):
    return LOADERS[name]()
