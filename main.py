from pathlib import Path
import csv
import io
import os
import ssl
import urllib.request
import zipfile

import numpy as np

from real_data import (
    AdamMLPRegressor,
    StandardScaler1D,
    linear_regression_predict,
    make_feature_scaler,
    print_metrics,
    tensor_train_predict,
    train_test_split_numpy,
)
from kernel_ridge_solvers import predict_kernel_ridge_model, solve_kernel_ridge_model


# =============================================================================
# Spyder settings: edit these values, then press Run.
# =============================================================================

RANDOM_SEED = 50
TRAIN_FRACTION = 0.90
DATA_FRACTION = 1.0

# Choose "appliances" or "superconductivity".
DATASET_NAME = "superconductivity"

# Use None for all usable continuous features.
# Appliances has 26 after dropping date/lights; superconductivity has 80 after
# dropping critical_temp/number_of_elements. Set an integer for a subset.
FEATURE_DIM = None

# Optional row cap for quick debugging. Use None for the full selected dataset.
MAX_ROWS = None
USE_DATA_CACHE = False

# Preprocessing and basis choice.
FEATURE_SCALER = "quantile"  # Choose "quantile" or "minmax".
BASIS_TYPE = "local_hat"  # Choose "legendre" or "local_hat".

# Exact kernel ridge and TT knobs.
N_BASIS = 20
RIDGE_PENALTY = 0.05
TT_RANK = 30
NYSTROM_S = 200

# Set this to True if you want Spyder to ask for basis, n, lambda,
# and rank in the console every time you run this file.
ASK_FOR_KERNEL_SETTINGS = False

EXACT_KERNEL_CACHE = False
RUN_KERNEL = True
RUN_KERNEL_PREDICTION = True
RUN_TT = True

# Neural network baseline.
NN_HIDDEN = (128, 64)
NN_EPOCHS = 300
NN_BATCH_SIZE = 256
NN_LEARNING_RATE = 0.001
NN_L2 = 0.0001

# Random forest baseline. Requires scikit-learn in your Spyder environment.
RUN_RANDOM_FOREST = True
RF_N_ESTIMATORS = 1000
RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = 2
RF_MAX_FEATURES = "sqrt"
RF_N_JOBS = -1


DATASET_URLS = {
    "appliances": "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
    "superconductivity": "https://archive.ics.uci.edu/static/public/464/superconductivty+data.zip",
}


DATASET_LABELS = {
    "appliances": "Appliances Energy Prediction",
    "superconductivity": "Superconductivity",
}


CONTINUOUS_FEATURE_NOTES = {
    "appliances": (
        "dropped date and lights; kept continuous temperature, humidity, "
        "weather, and rv features"
    ),
    "superconductivity": (
        "dropped critical_temp and number_of_elements; kept continuous "
        "composition features"
    ),
}


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _env_tuple_int(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return tuple(int(width) for width in value.split(",") if width.strip())


def _env_optional_int(name, default):
    value = os.getenv(name)
    if value is None:
        return default

    value = value.strip()
    if value.lower() in {"", "none", "null"}:
        return None
    return int(value)


# Optional terminal overrides. In Spyder, just edit the settings above.
DATASET_NAME = os.getenv("KTT_DATASET", DATASET_NAME).strip().lower()
RANDOM_SEED = int(os.getenv("KTT_SEED", RANDOM_SEED))
TRAIN_FRACTION = float(os.getenv("KTT_TRAIN_FRACTION", TRAIN_FRACTION))
if "KTT_TEST_SIZE" in os.environ:
    TRAIN_FRACTION = 1.0 - float(os.environ["KTT_TEST_SIZE"])
DATA_FRACTION = float(os.getenv("KTT_DATA_FRACTION", DATA_FRACTION))
FEATURE_DIM = _env_optional_int("KTT_FEATURE_DIM", FEATURE_DIM)
MAX_ROWS = _env_optional_int("KTT_MAX_ROWS", MAX_ROWS)
USE_DATA_CACHE = _env_bool("KTT_USE_DATA_CACHE", USE_DATA_CACHE)
FEATURE_SCALER = os.getenv("KTT_FEATURE_SCALER", FEATURE_SCALER)
BASIS_TYPE = os.getenv("KTT_BASIS_TYPE", BASIS_TYPE)
N_BASIS = int(os.getenv("KTT_N_BASIS", N_BASIS))
RIDGE_PENALTY = float(os.getenv("KTT_RIDGE", os.getenv("KTT_LAMBDA", RIDGE_PENALTY)))
TT_RANK = int(os.getenv("KTT_RANK", TT_RANK))
NYSTROM_S = int(os.getenv("KTT_NYSTROM_S", NYSTROM_S))
ASK_FOR_KERNEL_SETTINGS = _env_bool("KTT_ASK", ASK_FOR_KERNEL_SETTINGS)
EXACT_KERNEL_CACHE = _env_bool("KTT_EXACT_KERNEL_CACHE", EXACT_KERNEL_CACHE)
RUN_KERNEL = _env_bool("KTT_RUN_KERNEL", RUN_KERNEL)
RUN_KERNEL_PREDICTION = _env_bool(
    "KTT_KERNEL_PREDICTION",
    _env_bool("KTT_EXACT_KERNEL", RUN_KERNEL_PREDICTION),
)
RUN_TT = _env_bool("KTT_TT", RUN_TT)
NN_HIDDEN = _env_tuple_int("KTT_NN_HIDDEN", NN_HIDDEN)
NN_EPOCHS = int(os.getenv("KTT_NN_EPOCHS", NN_EPOCHS))
NN_BATCH_SIZE = int(os.getenv("KTT_NN_BATCH_SIZE", NN_BATCH_SIZE))
NN_LEARNING_RATE = float(os.getenv("KTT_NN_LR", NN_LEARNING_RATE))
NN_L2 = float(os.getenv("KTT_NN_L2", NN_L2))
RUN_RANDOM_FOREST = _env_bool("KTT_RUN_RANDOM_FOREST", RUN_RANDOM_FOREST)
RF_N_ESTIMATORS = int(os.getenv("KTT_RF_N_ESTIMATORS", RF_N_ESTIMATORS))
RF_MAX_DEPTH = os.getenv("KTT_RF_MAX_DEPTH", RF_MAX_DEPTH)
if RF_MAX_DEPTH not in {None, "None", "none", ""}:
    RF_MAX_DEPTH = int(RF_MAX_DEPTH)
else:
    RF_MAX_DEPTH = None
RF_MIN_SAMPLES_LEAF = int(os.getenv("KTT_RF_MIN_SAMPLES_LEAF", RF_MIN_SAMPLES_LEAF))
RF_MAX_FEATURES = os.getenv("KTT_RF_MAX_FEATURES", RF_MAX_FEATURES)
RF_N_JOBS = int(os.getenv("KTT_RF_N_JOBS", RF_N_JOBS))


def _safe_token(value):
    return str(value).replace("/", "_").replace(" ", "_")


def _zip_path(dataset_name):
    return Path(__file__).with_name(f"{_safe_token(dataset_name)}.zip")


def _cache_path(dataset_name, feature_dim, max_rows):
    dim_token = "all_features" if feature_dim is None else f"p{feature_dim}"
    row_token = "all" if max_rows is None else f"n{max_rows}"
    return Path(__file__).with_name(
        f"{_safe_token(dataset_name)}_{dim_token}_{row_token}.npz"
    )


def _exact_kernel_cache_path(dataset_name, feature_dim):
    dim_token = "all_features" if feature_dim is None else f"p{feature_dim}"
    return Path(__file__).with_name(
        f"{_safe_token(dataset_name)}_{dim_token}_exact_kernel_cache.npz"
    )


def download_file(url, path):
    if path.exists():
        return

    try:
        import certifi

        ssl_context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ssl_context = ssl.create_default_context()

    with urllib.request.urlopen(url, context=ssl_context) as response:
        path.write_bytes(response.read())


def _dict_reader_from_bytes(raw_bytes):
    text = raw_bytes.decode("utf-8", errors="replace")
    return csv.DictReader(io.StringIO(text))


def _read_first_matching_file_from_zip(zip_path, suffixes):
    suffixes = tuple(s.lower() for s in suffixes)

    with zipfile.ZipFile(zip_path, "r") as z:
        names = [
            name
            for name in z.namelist()
            if name.lower().endswith(suffixes)
            and "__macosx" not in name.lower()
            and not Path(name).name.startswith(".")
        ]
        if len(names) == 0:
            raise RuntimeError(f"No file ending in {suffixes} found inside {zip_path}.")

        return names[0], z.read(names[0])


def _finite_xy_from_lists(rows, targets):
    X = np.asarray(rows, dtype=float)
    y = np.asarray(targets, dtype=float)

    if X.ndim == 1:
        X = X.reshape(-1, 1)

    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    return X[ok], y[ok]


def _numeric_rows_from_dict_reader(reader, target_name, feature_names, max_rows=None):
    rows = []
    targets = []

    for row in reader:
        if max_rows is not None and len(targets) >= max_rows:
            break

        try:
            y_value = float(row[target_name])
            x_value = [float(row[name]) for name in feature_names]
        except (KeyError, TypeError, ValueError):
            continue

        if np.isfinite(y_value) and np.all(np.isfinite(x_value)):
            targets.append(y_value)
            rows.append(x_value)

    return _finite_xy_from_lists(rows, targets)


def _load_from_cache(dataset_name, feature_dim, max_rows):
    if not USE_DATA_CACHE:
        return None

    cache_path = _cache_path(dataset_name, feature_dim, max_rows)
    if not cache_path.exists():
        return None

    data = np.load(cache_path)
    return data["X"], data["y"]


def _save_to_cache(dataset_name, feature_dim, max_rows, X, y):
    if not USE_DATA_CACHE:
        return

    cache_path = _cache_path(dataset_name, feature_dim, max_rows)
    np.savez(cache_path, X=X, y=y)


def load_appliances_data(feature_dim=None, max_rows=None):
    dataset_name = "appliances"
    cached = _load_from_cache(dataset_name, feature_dim, max_rows)
    if cached is not None:
        return cached

    zip_path = _zip_path(dataset_name)
    download_file(DATASET_URLS[dataset_name], zip_path)

    _, raw = _read_first_matching_file_from_zip(zip_path, [".csv"])
    reader = _dict_reader_from_bytes(raw)

    drop_names = {"date", "Appliances", "lights"}
    feature_names = [name for name in reader.fieldnames if name not in drop_names]
    if feature_dim is not None:
        feature_names = feature_names[:feature_dim]

    X, y = _numeric_rows_from_dict_reader(
        reader,
        target_name="Appliances",
        feature_names=feature_names,
        max_rows=max_rows,
    )
    _save_to_cache(dataset_name, feature_dim, max_rows, X, y)
    return X, y


def load_superconductivity_data(feature_dim=None, max_rows=None):
    dataset_name = "superconductivity"
    cached = _load_from_cache(dataset_name, feature_dim, max_rows)
    if cached is not None:
        return cached

    zip_path = _zip_path(dataset_name)
    download_file(DATASET_URLS[dataset_name], zip_path)

    with zipfile.ZipFile(zip_path, "r") as z:
        with z.open("train.csv") as f:
            raw = f.read()
    reader = _dict_reader_from_bytes(raw)

    feature_names = [
        name
        for name in reader.fieldnames
        if name not in {"critical_temp", "number_of_elements"}
    ]
    if feature_dim is not None:
        feature_names = feature_names[:feature_dim]

    X, y = _numeric_rows_from_dict_reader(
        reader,
        target_name="critical_temp",
        feature_names=feature_names,
        max_rows=max_rows,
    )
    _save_to_cache(dataset_name, feature_dim, max_rows, X, y)
    return X, y


def load_real_regression_data(dataset_name, feature_dim=None, max_rows=None):
    dataset_name = dataset_name.strip().lower()

    if dataset_name == "appliances":
        return load_appliances_data(feature_dim, max_rows)
    if dataset_name == "superconductivity":
        return load_superconductivity_data(feature_dim, max_rows)

    raise ValueError(
        f"Unknown DATASET_NAME={dataset_name!r}. Choose 'appliances' "
        "or 'superconductivity'."
    )


def sample_dataset_fraction(X, y, fraction, seed):
    if not (0.0 < fraction <= 1.0):
        raise ValueError("DATA_FRACTION must be in (0, 1].")
    if fraction == 1.0:
        return X, y

    n_keep = max(2, int(round(len(y) * fraction)))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(y), size=n_keep, replace=False)
    return X[indices], y[indices]


def _read_setting(prompt, default, cast):
    raw = input(f"{prompt} [{default}]: ").strip()
    if raw == "":
        return default
    return cast(raw)


def get_kernel_settings():
    basis_type = BASIS_TYPE
    n_basis = N_BASIS
    ridge_penalty = RIDGE_PENALTY
    tt_rank = TT_RANK

    if ASK_FOR_KERNEL_SETTINGS:
        print("Enter exact-kernel settings. Press Enter to keep the default.")
        basis_type = _read_setting("Basis type (legendre/local_hat)", basis_type, str)
        n_basis = _read_setting("Number of basis functions n", n_basis, int)
        ridge_penalty = _read_setting("Kernel ridge penalty lambda", ridge_penalty, float)
        tt_rank = _read_setting("TT rank", tt_rank, int)

    return basis_type, n_basis, ridge_penalty, tt_rank


def neural_network_predict(X_train, y_train, X_test):
    model = AdamMLPRegressor(
        input_dim=X_train.shape[1],
        hidden_layers=NN_HIDDEN,
        learning_rate=NN_LEARNING_RATE,
        batch_size=min(NN_BATCH_SIZE, len(X_train)),
        epochs=NN_EPOCHS,
        l2=NN_L2,
        seed=RANDOM_SEED,
    )
    return model.fit(X_train, y_train).predict(X_test)


def random_forest_predict(X_train, y_train, X_test):
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError:
        print("Random forest skipped: scikit-learn is not installed in this Python environment.")
        return None

    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        max_features=RF_MAX_FEATURES,
        n_jobs=RF_N_JOBS,
        random_state=RANDOM_SEED,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test)


def main():
    basis_type, n_basis, ridge_penalty, tt_rank = get_kernel_settings()

    X, y = load_real_regression_data(DATASET_NAME, FEATURE_DIM, MAX_ROWS)
    n_loaded = len(y)
    X, y = sample_dataset_fraction(X, y, DATA_FRACTION, RANDOM_SEED)

    test_fraction = 1.0 - TRAIN_FRACTION
    X_train_raw, X_test_raw, y_train, y_test = train_test_split_numpy(
        X, y, test_fraction, RANDOM_SEED
    )

    feature_scaler = make_feature_scaler(FEATURE_SCALER).fit(X_train_raw)
    X_train = feature_scaler.transform(X_train_raw)
    train_outside = feature_scaler.last_clipped_count_
    X_test = feature_scaler.transform(X_test_raw)
    test_outside = feature_scaler.last_clipped_count_

    target_scaler = StandardScaler1D().fit(y_train)
    y_train_scaled = target_scaler.transform(y_train)

    dim = X_train.shape[1]
    dataset_label = DATASET_LABELS[DATASET_NAME]
    feature_note = CONTINUOUS_FEATURE_NOTES[DATASET_NAME]

    print(f"{dataset_label} p={dim}:")
    print(
        f"data: N_loaded={n_loaded} N_used={len(y)} "
        f"N_train={len(y_train)} N_test={len(y_test)} dim={dim}"
    )
    print(
        f"dataset setting: DATASET_NAME={DATASET_NAME} FEATURE_DIM={FEATURE_DIM} "
        f"MAX_ROWS={MAX_ROWS} DATA_FRACTION={DATA_FRACTION} "
        f"USE_DATA_CACHE={USE_DATA_CACHE}"
    )
    print(f"features: {feature_note}")
    print(f"split: train={TRAIN_FRACTION:.2%} test={test_fraction:.2%}")
    print(f"feature scaler: {FEATURE_SCALER}")
    print(f"basis type: {basis_type}")
    print(
        f"kernel ridge: solver=exact n={n_basis} "
        f"alpha={1 / np.sqrt(dim * n_basis):.6f} "
        f"lambda={ridge_penalty} rank={tt_rank} s={NYSTROM_S}"
    )
    print(
        f"nn: hidden={NN_HIDDEN} epochs={NN_EPOCHS} batch={NN_BATCH_SIZE} "
        f"lr={NN_LEARNING_RATE} l2={NN_L2}"
    )
    if RUN_RANDOM_FOREST:
        print(
            f"rf: trees={RF_N_ESTIMATORS} max_depth={RF_MAX_DEPTH} "
            f"min_leaf={RF_MIN_SAMPLES_LEAF} max_features={RF_MAX_FEATURES}"
        )
    print(
        "preprocess: X scaler fit on train, outside-train-support entries "
        f"train={train_outside} test={test_outside}; y standardized for kernel solve"
    )

    if RUN_KERNEL:
        kernel_cache_path = (
            _exact_kernel_cache_path(DATASET_NAME, dim) if EXACT_KERNEL_CACHE else None
        )
        kernel_model = solve_kernel_ridge_model(
            X_train,
            y_train_scaled,
            n_basis,
            ridge_penalty,
            basis_type=basis_type,
            kernel_cache_path=kernel_cache_path,
        )
        aa = kernel_model["aa"]
        alpha = kernel_model["alpha"]

        print(
            "exact ridge result: "
            f"method={kernel_model['exact_method']} "
            f"cache_hit={kernel_model['kernel_cache_hit']}"
        )

        if RUN_KERNEL_PREDICTION:
            y_kernel_scaled = predict_kernel_ridge_model(X_train, X_test, kernel_model)
            y_kernel = target_scaler.inverse_transform(y_kernel_scaled)
            print_metrics("Kernel exact", y_test, y_kernel, target_scaler.mean_)

        if RUN_TT:
            y_tt_scaled = tensor_train_predict(
                X_train,
                X_test,
                aa,
                n_basis,
                alpha,
                tt_rank,
                NYSTROM_S,
                basis_type=basis_type,
            )
            y_tt = target_scaler.inverse_transform(y_tt_scaled)
            print_metrics("Kernel TT", y_test, y_tt, target_scaler.mean_)
    else:
        print("Kernel models skipped because KTT_RUN_KERNEL=0")

    y_lr = linear_regression_predict(X_train_raw, y_train, X_test_raw)
    print_metrics("Linear", y_test, y_lr, target_scaler.mean_)

    y_nn_scaled = neural_network_predict(X_train, y_train_scaled, X_test)
    y_nn = target_scaler.inverse_transform(y_nn_scaled)
    print_metrics("Neural net", y_test, y_nn, target_scaler.mean_)

    if RUN_RANDOM_FOREST:
        y_rf = random_forest_predict(X_train_raw, y_train, X_test_raw)
        if y_rf is not None:
            print_metrics("Random forest", y_test, y_rf, target_scaler.mean_)


if __name__ == "__main__":
    main()
