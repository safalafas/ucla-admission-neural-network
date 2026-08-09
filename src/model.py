"""Train the tanh MLP model and make predictions."""

import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

from .decorators import log_function
from .preprocessing import prepare_data, prepare_input


@log_function
def train_model(data):
    """Train the three-neuron tanh MLP classifier."""
    x_train, x_test, y_train, y_test, scaler, columns = prepare_data(data)
    model = MLPClassifier(
        hidden_layer_sizes=(3,),
        activation="tanh",
        batch_size=50,
        max_iter=200,
        random_state=123,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": columns,
        "test_accuracy": float(accuracy),
    }


@log_function
def predict_admission(trained, values):
    """Predict the derived admission class for one profile."""
    prepared = prepare_input(
        values, trained["feature_columns"], trained["scaler"]
    )
    probability = float(trained["model"].predict_proba(prepared)[0, 1])
    admitted = bool(trained["model"].predict(prepared)[0])
    return {"admitted": admitted, "probability": probability}
