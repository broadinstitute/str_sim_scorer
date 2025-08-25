from __future__ import annotations

import numpy as np


def assert_masked_arrays_equal(a: np.ma.MaskedArray, b: np.ma.MaskedArray):
    if not isinstance(a, np.ma.MaskedArray) or not isinstance(b, np.ma.MaskedArray):
        raise AssertionError("Both inputs must be numpy MaskedArrays")

    # Shape and dtype
    if a.shape != b.shape:
        raise AssertionError(f"Shapes differ: {a.shape} != {b.shape}")
    if a.dtype != b.dtype:
        raise AssertionError(f"Dtypes differ: {a.dtype} != {b.dtype}")

    # Data
    try:
        np.testing.assert_array_equal(a.data, b.data)
    except AssertionError as e:
        raise AssertionError(f"Data differs:\n{e}")

    # Mask
    try:
        np.testing.assert_array_equal(a.mask, b.mask)
    except AssertionError as e:
        raise AssertionError(f"Mask differs:\n{e}")

    # Fill value
    if a.fill_value != b.fill_value:
        raise AssertionError(f"Fill values differ: {a.fill_value} != {b.fill_value}")
