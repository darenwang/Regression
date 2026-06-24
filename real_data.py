import numpy as np

from basis_utils import generate_basis_matrix
from TT_utility import TT_prediction
from nystrom_non_uniform import cores_initialization


class MinMaxScaler01:
    def fit(self, X):
        self.min_ = X.min(axis=0)
        self.max_ = X.max(axis=0)
        self.scale_ = self.max_ - self.min_
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X, clip=True):
        X_scaled = (X - self.min_) / self.scale_
        if not clip:
            self.last_clipped_count_ = 0
            return X_scaled

        outside = (X_scaled < 0.0) | (X_scaled > 1.0)
        self.last_clipped_count_ = int(np.count_nonzero(outside))
        return np.clip(X_scaled, 0.0, 1.0)


class QuantileScaler01:
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.sorted_columns_ = [np.sort(X[:, j]) for j in range(X.shape[1])]
        self.n_samples_ = X.shape[0]
        self.last_clipped_count_ = 0
        return self

    def transform(self, X, clip=True):
        X = np.asarray(X, dtype=float)
        X_scaled = np.empty_like(X, dtype=float)
        outside_count = 0

        for j, values in enumerate(self.sorted_columns_):
            left = np.searchsorted(values, X[:, j], side="left")
            right = np.searchsorted(values, X[:, j], side="right")
            mid_rank = 0.5 * (left + right)
            X_scaled[:, j] = mid_rank / self.n_samples_

            outside_count += np.count_nonzero(
                (X[:, j] < values[0]) | (X[:, j] > values[-1])
            )

        self.last_clipped_count_ = int(outside_count)
        if clip:
            return np.clip(X_scaled, 0.0, 1.0)
        return X_scaled


def make_feature_scaler(name):
    name = name.strip().lower()
    if name in {"minmax", "min_max"}:
        return MinMaxScaler01()
    if name in {"quantile", "rank", "ecdf"}:
        return QuantileScaler01()
    raise ValueError("FEATURE_SCALER must be 'minmax' or 'quantile'")


class StandardScaler1D:
    def fit(self, y):
        self.mean_ = float(np.mean(y))
        self.scale_ = float(np.std(y))
        if self.scale_ == 0.0:
            self.scale_ = 1.0
        return self

    def transform(self, y):
        return (y - self.mean_) / self.scale_

    def inverse_transform(self, y):
        return y * self.scale_ + self.mean_


def train_test_split_numpy(X, y, test_size, seed):
    if 0.0 < test_size < 1.0:
        n_test = int(round(len(y) * test_size))
    else:
        n_test = int(test_size)

    if n_test <= 0 or n_test >= len(y):
        raise ValueError("test_size must leave at least one train and one test sample")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y))
    test_indices = indices[:n_test]
    train_indices = indices[n_test:]
    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def linear_regression_predict(X_train, y_train, X_test):
    train_design = np.column_stack([np.ones(len(X_train)), X_train])
    test_design = np.column_stack([np.ones(len(X_test)), X_test])
    coef = np.linalg.lstsq(train_design, y_train, rcond=None)[0]
    return test_design @ coef


class AdamMLPRegressor:
    def __init__(
        self,
        input_dim,
        hidden_layers=(64, 64),
        learning_rate=0.001,
        batch_size=128,
        epochs=1000,
        l2=0.0001,
        seed=0,
    ):
        self.layer_sizes = (input_dim, *hidden_layers, 1)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        self._initialize_parameters()

    def _initialize_parameters(self):
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            self.weights.append(self.rng.uniform(-limit, limit, size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))

        self.m_weights = [np.zeros_like(W) for W in self.weights]
        self.v_weights = [np.zeros_like(W) for W in self.weights]
        self.m_biases = [np.zeros_like(b) for b in self.biases]
        self.v_biases = [np.zeros_like(b) for b in self.biases]

    def _forward(self, X):
        activations = [X]
        pre_activations = []

        cur = X
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = cur @ W + b
            pre_activations.append(z)
            cur = np.tanh(z)
            activations.append(cur)

        z = cur @ self.weights[-1] + self.biases[-1]
        pre_activations.append(z)
        activations.append(z)
        return activations, pre_activations

    def _gradients(self, X, y):
        activations, pre_activations = self._forward(X)
        batch_size = len(X)
        grad = 2.0 * (activations[-1].reshape(-1) - y)[:, None] / batch_size

        grad_weights = [None] * len(self.weights)
        grad_biases = [None] * len(self.biases)
        for layer in range(len(self.weights) - 1, -1, -1):
            grad_weights[layer] = activations[layer].T @ grad
            if self.l2:
                grad_weights[layer] += self.l2 * self.weights[layer]
            grad_biases[layer] = grad.sum(axis=0)

            if layer > 0:
                grad = grad @ self.weights[layer].T
                grad *= 1.0 - np.tanh(pre_activations[layer - 1]) ** 2

        return grad_weights, grad_biases

    def fit(self, X, y):
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        step = 0

        for _ in range(self.epochs):
            indices = self.rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                batch_indices = indices[start : start + self.batch_size]
                X_batch = X[batch_indices]
                y_batch = y[batch_indices]

                grad_weights, grad_biases = self._gradients(X_batch, y_batch)
                step += 1

                for i in range(len(self.weights)):
                    self.m_weights[i] = (
                        beta1 * self.m_weights[i]
                        + (1.0 - beta1) * grad_weights[i]
                    )
                    self.v_weights[i] = (
                        beta2 * self.v_weights[i]
                        + (1.0 - beta2) * grad_weights[i] ** 2
                    )
                    self.m_biases[i] = (
                        beta1 * self.m_biases[i]
                        + (1.0 - beta1) * grad_biases[i]
                    )
                    self.v_biases[i] = (
                        beta2 * self.v_biases[i]
                        + (1.0 - beta2) * grad_biases[i] ** 2
                    )

                    m_w_hat = self.m_weights[i] / (1.0 - beta1**step)
                    v_w_hat = self.v_weights[i] / (1.0 - beta2**step)
                    m_b_hat = self.m_biases[i] / (1.0 - beta1**step)
                    v_b_hat = self.v_biases[i] / (1.0 - beta2**step)

                    self.weights[i] -= self.learning_rate * m_w_hat / (
                        np.sqrt(v_w_hat) + eps
                    )
                    self.biases[i] -= self.learning_rate * m_b_hat / (
                        np.sqrt(v_b_hat) + eps
                    )

        return self

    def predict(self, X):
        return self._forward(X)[0][-1].reshape(-1)


def tensor_train_predict(X_train, X_test, aa, n, alpha, rank, s, basis_type="legendre"):
    dim = X_train.shape[1]
    ranks = [rank for _ in range(dim)]
    ranks[0] = min(ranks[0], n)

    train_basis = generate_basis_matrix(n, dim, alpha**2, X_train, basis_type)
    cores = cores_initialization(
        len(X_train),
        dim,
        n,
        ranks,
        min(s, len(X_train)),
        train_basis,
        aa,
    ).all_cores()

    test_basis = generate_basis_matrix(n, dim, 1, X_test, basis_type)
    return TT_prediction().predict(dim, cores, test_basis)


def print_metrics(name, y_true, y_pred, train_mean):
    err = y_pred - y_true
    eps = np.finfo(float).eps
    rmse = np.sqrt(np.mean(err**2))
    mae = np.mean(np.abs(err))
    rel_y = np.linalg.norm(err) / max(np.linalg.norm(y_true), eps)
    rel_centered = np.linalg.norm(err) / max(np.linalg.norm(y_true - train_mean), eps)
    print(
        f"{name:16s} RMSE={rmse:8.4f} "
        f"MAE={mae:8.4f} rel_y={rel_y:8.5f} "
        f"rel_centered={rel_centered:8.5f}"
    )
