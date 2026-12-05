from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score


# 1. File paths

DATA_DIR = Path("data")

TRAIN_FILE = DATA_DIR / "MaskLength1_p1_Train_original.csv"
TEST_FILE = DATA_DIR / "MaskLength1_p1_Test_original.csv"


# 2. Experimental settings

BEAT_LEN = 55
HIDDEN_UNITS = 100

CLASSES = ["N", "S", "V", "F", "Q"]


# 3. Read CSV files

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)


# 4. Data preprocessing

def make_voltage_beat_data(df):

    labels_raw = (
        df["Label"]
        .astype(str)
        .str.strip()
    )

    # Remove wash data
    valid_mask = labels_raw.str.lower() != "wash"

    voltage = pd.to_numeric(
        df.loc[valid_mask, "Voltage"],
        errors="coerce"
    ).to_numpy()

    labels = (
        df.loc[valid_mask, "Label"]
        .astype(str)
        .str.strip()
        .to_numpy()
    )

    # Check invalid data
    if not np.isfinite(voltage).all():
        raise ValueError("Voltage contains invalid or missing values.")

    if len(voltage) == 0 or len(voltage) % BEAT_LEN != 0:
        raise ValueError("Invalid beat length.")

    # Reshape into ECG beats
    n_beats = len(voltage) // BEAT_LEN

    X = voltage.reshape(n_beats, BEAT_LEN)
    label_matrix = labels.reshape(n_beats, BEAT_LEN)

    y = label_matrix[:, 0]

    # Check labels within each beat
    if not np.all(label_matrix == y[:, None]):
        raise ValueError("Labels differ within a beat.")

    # Check class labels
    unknown = set(np.unique(y)) - set(CLASSES)

    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")

    return X, y


# 5. Generate Train / Test data

X_train, y_train = make_voltage_beat_data(train_df)
X_test, y_test = make_voltage_beat_data(test_df)


# 6. Standardization

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 7. Define models

models = {

    # Hidden layer = 0
    "0 Hidden (Logistic Regression)":

        LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=5000,
            random_state=42
        ),

    # Hidden layer = 1
    "1 Hidden (100)":

        MLPClassifier(
            hidden_layer_sizes=(HIDDEN_UNITS,),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=64,
            learning_rate_init=0.001,
            max_iter=1000,
            shuffle=True,
            early_stopping=False,
            random_state=42
        )
}


# 8. Train and evaluate

results = []

for model_name, model in models.items():

    model.fit(X_train_scaled, y_train)

    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    train_acc = accuracy_score(
        y_train, y_train_pred
    )

    test_acc = accuracy_score(
        y_test, y_test_pred
    )

    results.append({
        "Model": model_name,
        "Train_accuracy": train_acc,
        "Test_accuracy": test_acc
    })


# 9. Display results

results_df = pd.DataFrame(results)

print("ECG Voltage Baseline Results")
print()
print(results_df.to_string(index=False))
