def normalize_basis_type(basis_type):
    basis_type = basis_type.strip().lower()
    if basis_type in {"legendre", "poly", "polynomial"}:
        return "legendre"
    if basis_type in {"local_hat", "hat", "local", "piecewise_linear"}:
        return "local_hat"
    raise ValueError("BASIS_TYPE must be 'legendre' or 'local_hat'")


def generate_basis_matrix(n, dim, alpha, data, basis_type="legendre"):
    basis_type = normalize_basis_type(basis_type)
    if basis_type == "legendre":
        from polynomial import generate_basis_mat
    else:
        from local_basis import generate_basis_mat

    return generate_basis_mat(n, dim, alpha, data).compute()
