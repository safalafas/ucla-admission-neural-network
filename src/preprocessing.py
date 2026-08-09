"""Encode and scale the graduate admission data."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from .decorators import log_function


CATEGORICAL_COLUMNS = ["University_Rating", "Research"]


@log_function
def prepare_data(data):
    """Create the binary target, dummy variables, split, and scaling."""
    cleaned = data.drop(columns="Serial_No").copy()
    cleaned["Admit_Chance"] = (cleaned["Admit_Chance"] >= 0.8).astype(int)
    cleaned = pd.get_dummies(cleaned, columns=CATEGORICAL_COLUMNS, dtype=int)

    features = cleaned.drop(columns="Admit_Chance")
    target = cleaned["Admit_Chance"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=123,
        stratify=target,
    )
    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    return x_train_scaled, x_test_scaled, y_train, y_test, scaler, list(features.columns)


def prepare_input(values, feature_columns, scaler):
    """Encode and scale one applicant profile."""
    input_data = pd.DataFrame([values])
    input_data = pd.get_dummies(input_data, columns=CATEGORICAL_COLUMNS, dtype=int)
    input_data = input_data.reindex(columns=feature_columns, fill_value=0)
    return scaler.transform(input_data)
