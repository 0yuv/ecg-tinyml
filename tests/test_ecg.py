import numpy as np
import pytest

from ecgtiny import data as D


def test_aami_mapping_covers_common_symbols():
    for sym in ["N", "L", "R", "V", "A", "F"]:
        assert sym in D.AAMI_MAP
        assert D.AAMI_MAP[sym] in D.CLASSES


def test_splits_are_disjoint():
    # No patient may appear in both DS1 and DS2 — the inter-patient guarantee.
    assert set(D.DS1) & set(D.DS2) == set()


def test_window_width_matches_constant():
    assert D.WINDOW_BEFORE + D.WINDOW_AFTER == 200


def test_record_load_shapes():
    beats, labels, sig = D.load_record("100")
    assert beats.ndim == 2 and beats.shape[1] == 200
    assert len(beats) == len(labels)
    assert beats.dtype == np.float32
    # Per-beat normalisation: each beat has ~unit variance.
    assert np.allclose(beats.std(axis=1), 1.0, atol=1e-3)


def test_labels_in_range():
    _, labels, _ = D.load_record("100")
    assert labels.min() >= 0 and labels.max() < len(D.CLASSES)
