"""MIT-BIH Arrhythmia Database loader with the AAMI 5-class mapping.

Two things here matter more than the model:

1. **AAMI 5-class grouping.** The database has ~15 beat annotations; AAMI reduces
   them to N (normal), S (supraventricular ectopic), V (ventricular ectopic),
   F (fusion), Q (unknown). Unmappable beats are dropped.

2. **The inter-patient split (de Chazal et al. 2004).** Records are split into
   DS1 (train) and DS2 (test) by *patient*, never by beat. A random split leaks
   the same patient's beats across train and test and inflates accuracy wildly.

This module reads the PhysioNet MIT-BIH distribution directly (no download in
code); point DATA_ROOT at the unzipped directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import wfdb
except ImportError:  # pragma: no cover
    wfdb = None

DATA_ROOT = Path("/tmp/mitdb/mit-bih-arrhythmia-database-1.0.0")

# de Chazal's standard split.
DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]

# AAMI mapping from MIT-BIH annotation symbols.
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
CLASSES = ["N", "S", "V", "F", "Q"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

WINDOW_BEFORE = 90   # samples before R peak at 360 Hz
WINDOW_AFTER = 110


def load_record(rec_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (beats, labels, lead) for one record.

    beats: (n_beats, WINDOW_BEFORE + WINDOW_AFTER) float32 from lead 0 (MLII)
    labels: (n_beats,) int class index
    """
    local = DATA_ROOT / rec_id
    if local.exists():
        rec = wfdb.rdrecord(str(local), channels=[0])
        ann = wfdb.rdann(str(local), "atr")
    else:
        # No local copy: let wfdb fetch the record from PhysioNet (open access).
        rec = wfdb.rdrecord(rec_id, pn_dir="mitdb", channels=[0])
        ann = wfdb.rdann(rec_id, "atr", pn_dir="mitdb")
    sig = rec.p_signal[:, 0].astype(np.float32)
    width = WINDOW_BEFORE + WINDOW_AFTER

    beats, labels = [], []
    for sample, sym in zip(ann.sample, ann.symbol):
        if sym not in AAMI_MAP:
            continue
        a = sample - WINDOW_BEFORE
        b = sample + WINDOW_AFTER
        if a < 0 or b > len(sig):
            continue
        seg = sig[a:b]
        if not np.isfinite(seg).all():
            continue
        # Per-beat normalisation so amplitude drift does not dominate.
        seg = (seg - seg.mean()) / (seg.std() + 1e-8)
        beats.append(seg)
        labels.append(CLASS_TO_IDX[AAMI_MAP[sym]])

    if not beats:
        return np.zeros((0, width), np.float32), np.zeros(0, np.int64), sig
    return np.stack(beats), np.array(labels, np.int64), sig


def load_split(records: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X, y = [], []
    for r in records:
        b, l, _ = load_record(r)
        if len(b):
            X.append(b)
            y.append(l)
    return np.concatenate(X), np.concatenate(y)


def load_ds1_ds2() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Xtr, ytr = load_split(DS1)
    Xte, yte = load_split(DS2)
    return Xtr, ytr, Xte, yte


if __name__ == "__main__":
    Xtr, ytr, Xte, yte = load_ds1_ds2()
    print(f"DS1: {Xtr.shape}  DS2: {Xte.shape}")
    for name, y in (("DS1", ytr), ("DS2", yte)):
        counts = np.bincount(y, minlength=len(CLASSES))
        print(f"{name} class counts:", dict(zip(CLASSES, counts.tolist())))
