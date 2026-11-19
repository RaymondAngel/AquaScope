"""Train comparable regressors with shared, untouched held-out test molecules."""

import copy
import random
import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42


def score_predictions(actual, predicted) -> dict:
    """Report MAE/RMSE in log10(mol/L) and the unitless coefficient of determination."""
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R²": float(r2_score(actual, predicted))}


def fit_torch(x_train, y_train, x_val, y_val):
    """Train a 32/16-unit PyTorch network, restoring the best validation checkpoint."""
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    network = torch.nn.Sequential(torch.nn.Linear(x_train.shape[1], 32), torch.nn.ReLU(),
                                  torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    optimizer = torch.optim.Adam(network.parameters(), lr=0.005)
    loss_function = torch.nn.MSELoss()
    inputs = torch.tensor(x_train, dtype=torch.float32)
    targets = torch.tensor(y_train[:, None], dtype=torch.float32)
    validation = torch.tensor(x_val, dtype=torch.float32)
    expected = torch.tensor(y_val[:, None], dtype=torch.float32)
    best_loss, stale, best_weights = float("inf"), 0, None
    for _ in range(500):
        network.train()
        optimizer.zero_grad()
        loss = loss_function(network(inputs), targets)
        loss.backward()
        optimizer.step()
        network.eval()
        with torch.no_grad():
            validation_loss = loss_function(network(validation), expected).item()
        if validation_loss < best_loss - 0.0001:
            best_loss, stale = validation_loss, 0
            best_weights = copy.deepcopy(network.state_dict())
        else:
            stale += 1
        if stale >= 40:
            break
    network.load_state_dict(best_weights)
    network.eval()
    return network


def fit_tensorflow(x_train, y_train, x_val, y_val):
    """Train the same 32/16-unit architecture in TensorFlow using validation early stopping."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)
    network = tf.keras.Sequential([
        tf.keras.Input(shape=(x_train.shape[1],)), tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(1),
    ])
    network.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.005), loss="mse")
    network.fit(x_train, y_train, validation_data=(x_val, y_val), epochs=500,
                batch_size=len(x_train), verbose=0,
                callbacks=[tf.keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=40, min_delta=0.0001, restore_best_weights=True)])
    return network


def model_predict(model, name, features):
    """Adapt each framework's inference API to a one-dimensional NumPy prediction array."""
    if name == "PyTorch":
        import torch
        with torch.no_grad():
            return model(torch.tensor(features, dtype=torch.float32)).numpy().ravel()
    if name == "TensorFlow":
        return np.asarray(model(features, training=False)).ravel()
    return np.asarray(model.predict(features)).ravel()


def train_models(features, targets, include_neural=False):
    """Use 60/20/20 train/validation/test partitions and fit preprocessing on training only.

    Random forest is fixed in advance; neural stopping uses validation only.
    All reported model metrics use the same test set, never the stopping set.
    """
    random.seed(SEED)
    np.random.seed(SEED)
    indices = np.arange(len(targets))
    train_val, test = train_test_split(indices, test_size=0.2, random_state=SEED)
    train, validation = train_test_split(train_val, test_size=0.25, random_state=SEED)
    scaler = StandardScaler().fit(features[train])
    scaled = scaler.transform(features).astype(np.float32)
    models = {
        "Mean baseline": DummyRegressor().fit(scaled[train], targets[train]),
        "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                               random_state=SEED, n_jobs=-1).fit(scaled[train], targets[train]),
    }
    if include_neural:
        models["PyTorch"] = fit_torch(scaled[train], targets[train], scaled[validation], targets[validation])
        models["TensorFlow"] = fit_tensorflow(scaled[train], targets[train], scaled[validation], targets[validation])
    predictions = {name: model_predict(model, name, scaled[test]) for name, model in models.items()}
    scores = {name: score_predictions(targets[test], predicted) for name, predicted in predictions.items()}
    return {"models": models, "scaler": scaler, "scores": scores, "predictions": predictions,
            "train": train, "validation": validation, "test": test,
            "training_min": features[train].min(axis=0), "training_max": features[train].max(axis=0)}


def predict_molecule(bundle, descriptors):
    """Predict logS for one molecule using the training-fitted descriptor transformation."""
    inputs = bundle["scaler"].transform(descriptors.reshape(1, -1)).astype(np.float32)
    return {name: float(model_predict(model, name, inputs)[0])
            for name, model in bundle["models"].items() if name != "Mean baseline"}
