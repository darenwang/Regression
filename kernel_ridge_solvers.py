from pathlib import Path
import hashlib

import numpy as np

from basis_utils import generate_basis_matrix, normalize_basis_type

try:
    import scipy.linalg as scipy_linalg
except ImportError:
    scipy_linalg = None


def kernel_cross_matrix(X_left, X_right, n, left_alpha, right_alpha, basis_type="legendre"):
    dim = X_left.shape[1]
    basis_type = normalize_basis_type(basis_type)
    left_basis = generate_basis_matrix(n, dim, left_alpha, X_left, basis_type)
    right_basis = generate_basis_matrix(n, dim, right_alpha, X_right, basis_type)

    K = np.ones((len(X_left), len(X_right)), dtype=float)
    for dd in range(dim):
        K *= left_basis[:, dd, :] @ right_basis[:, dd, :].T
    return K


def array_fingerprint(X):
    X_contiguous = np.ascontiguousarray(X)
    hasher = hashlib.blake2b(digest_size=16)
    hasher.update(str(X_contiguous.shape).encode("ascii"))
    hasher.update(str(X_contiguous.dtype).encode("ascii"))
    hasher.update(X_contiguous.view(np.uint8))
    return hasher.hexdigest()


def load_or_build_train_kernel(X_train, n, alpha, basis_type="legendre", cache_path=None):
    basis_type = normalize_basis_type(basis_type)
    x_hash = array_fingerprint(X_train)
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            with np.load(cache_path) as cached:
                if "basis_type" in cached.files:
                    cached_basis_type = str(cached["basis_type"].item())
                else:
                    cached_basis_type = "legendre"
                if (
                    int(cached["n"]) == n
                    and np.isclose(float(cached["alpha"]), alpha)
                    and cached_basis_type == basis_type
                    and str(cached["x_hash"]) == x_hash
                ):
                    return cached["K"], True

    K = kernel_cross_matrix(X_train, X_train, n, alpha, alpha, basis_type)
    K = 0.5 * (K + K.T)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache_path, K=K, n=n, alpha=alpha, basis_type=basis_type, x_hash=x_hash)

    return K, False


def solve_spd_kernel_system(K, y, ridge_penalty):
    A = K.copy()
    diagonal = np.diag_indices_from(A)
    A[diagonal] += ridge_penalty

    if scipy_linalg is not None:
        try:
            factor = scipy_linalg.cho_factor(A, lower=True, check_finite=False)
            return scipy_linalg.cho_solve(factor, y, check_finite=False), "cholesky"
        except scipy_linalg.LinAlgError:
            pass

    try:
        L = np.linalg.cholesky(A)
        tmp = np.linalg.solve(L, y)
        return np.linalg.solve(L.T, tmp), "cholesky"
    except np.linalg.LinAlgError:
        return np.linalg.solve(A, y), "solve"


def solve_kernel_ridge_exact(
    X_train,
    y_train,
    n,
    ridge_penalty,
    basis_type="legendre",
    kernel_cache_path=None,
):
    if ridge_penalty <= 0.0:
        raise ValueError("Exact Cholesky kernel ridge needs ridge_penalty > 0")

    dim = X_train.shape[1]
    basis_type = normalize_basis_type(basis_type)
    alpha = 1 / np.sqrt(dim * n)
    K, cache_hit = load_or_build_train_kernel(
        X_train,
        n,
        alpha,
        basis_type=basis_type,
        cache_path=kernel_cache_path,
    )
    aa, exact_method = solve_spd_kernel_system(K, y_train, ridge_penalty)

    return {
        "solver": "exact",
        "aa": aa,
        "alpha": alpha,
        "basis_type": basis_type,
        "n_basis": n,
        "ridge_penalty": ridge_penalty,
        "exact_method": exact_method,
        "kernel_cache_hit": cache_hit,
        "kernel_cache_path": None if kernel_cache_path is None else str(kernel_cache_path),
    }


def solve_kernel_ridge_model(
    X_train,
    y_train,
    n,
    ridge_penalty,
    basis_type="legendre",
    kernel_cache_path=None,
):
    return solve_kernel_ridge_exact(
        X_train,
        y_train,
        n,
        ridge_penalty,
        basis_type=basis_type,
        kernel_cache_path=kernel_cache_path,
    )


def predict_kernel_ridge_model(X_train, X_test, model):
    n = model["n_basis"]
    alpha = model["alpha"]
    basis_type = model.get("basis_type", "legendre")

    K_test_train = kernel_cross_matrix(X_test, X_train, n, 1.0, alpha**2, basis_type)
    return K_test_train @ model["aa"]
