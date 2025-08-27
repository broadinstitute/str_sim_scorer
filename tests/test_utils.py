from __future__ import annotations

from typing import Union

import numpy as np


def assert_np_arrays_equal(
    x: Union[np.ndarray, np.ma.MaskedArray],
    y: Union[np.ndarray, np.ma.MaskedArray],
    strict: bool = True,
) -> None:
    """
    Assert two numpy (masked) arrays are equal.

    :param x: a numpy arary or masked array
    :param y: a numpy arary or masked array
    :param strict: passed to `numpy.testing.assert_array_equal`
    """

    if type(x) is np.ndarray and type(y) is np.ndarray:
        return np.testing.assert_array_equal(x, y, strict=strict)
    elif (type(x) is np.ma.MaskedArray and type(y) is np.ndarray) or (
        type(x) is np.ndarray and type(y) is np.ma.MaskedArray
    ):
        raise AssertionError("arrays must have the same class")

    # force type narrowing to help pyright
    assert type(x) is np.ma.MaskedArray
    assert type(y) is np.ma.MaskedArray

    # mask
    np.testing.assert_array_equal(x.mask, y.mask, err_msg="Masks are different")

    # fill value
    if x.fill_value != y.fill_value:
        raise AssertionError(f"Fill values differ: {x.fill_value} != {y.fill_value}")

    # data
    np.testing.assert_array_equal(x.filled(), y.filled(), strict=strict)

    return None
