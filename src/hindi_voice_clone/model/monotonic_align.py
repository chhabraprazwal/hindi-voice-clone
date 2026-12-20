"""Windows-native monotonic alignment search (`maximum_path`) with Numba + NumPy fallback."""

from __future__ import annotations

import numpy as np
import torch

try:
    from numba import njit, prange

    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - optional fallback when numba is unavailable
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:

    @njit
    def _maximum_path_each_numba(
        path: np.ndarray,
        value: np.ndarray,
        t_y: int,
        t_x: int,
        max_neg_val: float = -1e9,
    ) -> None:
        if t_y <= 0 or t_x <= 0:
            return
        index = t_x - 1

        for y in range(t_y):
            x_start = 0
            tmp_start = t_x + y - t_y
            if tmp_start > x_start:
                x_start = tmp_start
            x_end = y + 1
            if t_x < x_end:
                x_end = t_x

            for x in range(x_start, x_end):
                if x == y:
                    v_cur = max_neg_val
                else:
                    v_cur = value[y - 1, x]

                if x == 0:
                    if y == 0:
                        v_prev = 0.0
                    else:
                        v_prev = max_neg_val
                else:
                    v_prev = value[y - 1, x - 1]

                value[y, x] += v_prev if v_prev > v_cur else v_cur

        for y in range(t_y - 1, -1, -1):
            path[y, index] = 1
            if index != 0 and y != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
                index -= 1

    @njit(parallel=True)
    def maximum_path_c(
        paths: np.ndarray,
        values: np.ndarray,
        t_ys: np.ndarray,
        t_xs: np.ndarray,
    ) -> None:
        b = paths.shape[0]
        for i in prange(b):
            _maximum_path_each_numba(paths[i], values[i], int(t_ys[i]), int(t_xs[i]))

else:  # pragma: no cover - fallback when numba is not installed

    def maximum_path_c(
        paths: np.ndarray,
        values: np.ndarray,
        t_ys: np.ndarray,
        t_xs: np.ndarray,
    ) -> None:
        maximum_path_numpy(paths, values, t_ys, t_xs)


def maximum_path_numpy(
    paths: np.ndarray,
    values: np.ndarray,
    t_ys: np.ndarray,
    t_xs: np.ndarray,
    max_neg_val: float = -1e9,
) -> None:
    """Pure-NumPy implementation matching VITS `core.pyx` DP recurrence exactly."""
    b = paths.shape[0]
    for i in range(b):
        path = paths[i]
        value = values[i]
        t_y = int(t_ys[i])
        t_x = int(t_xs[i])
        if t_y <= 0 or t_x <= 0:
            continue
        index = t_x - 1

        for y in range(t_y):
            x_start = max(0, t_x + y - t_y)
            x_end = min(t_x, y + 1)
            for x in range(x_start, x_end):
                if x == y:
                    v_cur = max_neg_val
                else:
                    v_cur = float(value[y - 1, x])
                if x == 0:
                    if y == 0:
                        v_prev = 0.0
                    else:
                        v_prev = max_neg_val
                else:
                    v_prev = float(value[y - 1, x - 1])
                value[y, x] += v_prev if v_prev > v_cur else v_cur

        for y in range(t_y - 1, -1, -1):
            path[y, index] = 1
            if index != 0 and y != 0 and (index == y or value[y - 1, index] < value[y - 1, index - 1]):
                index -= 1


def maximum_path(
    neg_cent: np.ndarray | torch.Tensor,
    mask: np.ndarray | torch.Tensor,
    use_numba: bool = True,
) -> torch.Tensor:
    """Compute most likely monotonic alignment path for `(B, T_spec, T_text)` scores.

    Args:
        neg_cent: Log-likelihood matrix of shape `(batch_size, t_y, t_x)`.
        mask: Binary mask of shape `(batch_size, t_y, t_x)`.
        use_numba: Use Numba `@njit(parallel=True)` when available (else NumPy fallback).

    Returns:
        Binary alignment tensor of shape `(batch_size, t_y, t_x)` on `neg_cent`'s device/dtype
        (or `torch.float32` CPU tensor if NumPy arrays were supplied).
    """
    is_tensor = isinstance(neg_cent, torch.Tensor)
    if is_tensor:
        device = neg_cent.device
        out_dtype = neg_cent.dtype if neg_cent.dtype.is_floating_point else torch.float32
        neg_cent_np = np.ascontiguousarray(
            neg_cent.detach().to(device="cpu", dtype=torch.float32).numpy()
        )
    else:
        device = torch.device("cpu")
        out_dtype = torch.float32
        neg_cent_np = np.ascontiguousarray(np.asarray(neg_cent, dtype=np.float32).copy())

    if isinstance(mask, torch.Tensor):
        mask_np = mask.detach().to(device="cpu").numpy()
    else:
        mask_np = np.asarray(mask)

    if neg_cent_np.ndim != 3 or mask_np.shape != neg_cent_np.shape:
        raise ValueError(
            f"neg_cent and mask must be 3D with identical shapes; "
            f"got neg_cent={neg_cent_np.shape}, mask={mask_np.shape}"
        )

    mask_bool = mask_np > 0.5
    values = neg_cent_np * mask_bool.astype(np.float32)
    paths = np.zeros(values.shape, dtype=np.int32)

    t_ys = mask_bool.sum(axis=1)[:, 0].astype(np.int32)
    t_xs = mask_bool.sum(axis=2)[:, 0].astype(np.int32)

    # Guard against degenerate rows where t_y < t_x (monotonic path requires t_y >= t_x).
    for b_idx in range(values.shape[0]):
        if t_xs[b_idx] > t_ys[b_idx] and t_ys[b_idx] > 0:
            t_xs[b_idx] = t_ys[b_idx]

    if use_numba and _NUMBA_AVAILABLE:
        maximum_path_c(paths, values, t_ys, t_xs)
    else:
        maximum_path_numpy(paths, values, t_ys, t_xs)

    path_tensor = torch.from_numpy(paths).to(device=device, dtype=out_dtype)
    return path_tensor


__all__ = [
    "_NUMBA_AVAILABLE",
    "maximum_path",
    "maximum_path_c",
    "maximum_path_numpy",
]
