import numpy as np
import pandas as pd
import requests

from io import BytesIO
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# 1. Experimental settings

GITHUB_BASE = (
    "https://raw.githubusercontent.com/"
    "001J001/ECG_classification/main/data"
)

OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "LogisticRegression_M5_N3_Trial5_I4.xlsx"

M = 5
N = 3
BEAT_LENGTH = 55
EXPANDED_LENGTH = M * BEAT_LENGTH

TRIAL = "Trial5"
SHEET_NAME = "Sheet2"
DEVICE = "I4"

CLASSES = ["N", "S", "V", "F", "Q"]

MASKS = [
    "p1p1m1m1p1",
    "m1p1p1p1p1",
    "m1p1m1m1m1"
]


# 2. Data preprocessing

def make_beat_data(df):

    labels = df["label"].astype(str).str.strip()
    keep = labels.str.lower() != "wash"

    current = pd.to_numeric(
        df.loc[keep, f"{DEVICE} Current (uA)"],
        errors="coerce"
    ).to_numpy()

    if len(current) == 0 or not np.isfinite(current).all():
        raise ValueError("Invalid current data.")

    if len(current) % EXPANDED_LENGTH != 0:
        raise ValueError("Invalid beat length.")

    X = current.reshape(-1, EXPANDED_LENGTH)

    label_matrix = labels[keep].to_numpy().reshape(
        -1, EXPANDED_LENGTH
    )

    y = label_matrix[:, 0]

    if not np.all(label_matrix == y[:, None]):
        raise ValueError("Labels differ within a beat.")

    if set(y) != set(CLASSES):
        raise ValueError("Invalid or missing class labels.")

    return X, y


# 3. Load data from GitHub and standardization

def read_github_excel(mask, split):

    url = (
        f"{GITHUB_BASE}/"
        f"Masklength{M}_{mask}_{split}.xlsx"
    )

    response = requests.get(url, timeout=60)
    response.raise_for_status()

    if not response.content.startswith(b"PK"):
        raise ValueError(f"Invalid Excel file: {url}")

    return pd.read_excel(
        BytesIO(response.content),
        sheet_name=SHEET_NAME,
        usecols=[f"{DEVICE} Current (uA)", "label"],
        engine="openpyxl"
    )


data = {}

for mask in MASKS:

    train_df = read_github_excel(mask, "Train")
    test_df = read_github_excel(mask, "Test")

    X_train, y_train = make_beat_data(train_df)
    X_test, y_test = make_beat_data(test_df)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    data[mask] = (
        X_train, y_train, X_test, y_test
    )


# 4. Combine reservoir states

selected = [data[mask] for mask in MASKS]

y_train = selected[0][1]
y_test = selected[0][3]

for d in selected[1:]:

    if not (
        np.array_equal(y_train, d[1])
        and np.array_equal(y_test, d[3])
    ):
        raise ValueError("Labels differ between masks.")

X_train = np.stack(
    [d[0] for d in selected], axis=2
).reshape(len(y_train), -1)

X_test = np.stack(
    [d[2] for d in selected], axis=2
).reshape(len(y_test), -1)


# 5. Logistic Regression

model = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=10000,
    random_state=42
)

model.fit(X_train, y_train)


# 6. Performance evaluation

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

train_accuracy = accuracy_score(
    y_train, y_train_pred
)

test_accuracy = accuracy_score(
    y_test, y_test_pred
)


# 7. Save results

results_df = pd.DataFrame([{
    "Trial": TRIAL,
    "Device": DEVICE,
    "M": M,
    "N": N,
    "Masks": "+".join(MASKS),
    "Num_features": X_train.shape[1],
    "Train_accuracy": train_accuracy,
    "Test_accuracy": test_accuracy
}])

results_df.to_excel(
    OUTPUT_FILE,
    sheet_name="Results",
    index=False
)

print("Train Accuracy:", train_accuracy)
print("Test Accuracy:", test_accuracy)
print("Saved:", OUTPUT_FILE.resolve())

print()
print(results_df.to_string(index=False))


# Optional: Automatic download in Google Colab

try:
    from google.colab import files
    files.download(str(OUTPUT_FILE))
except ImportError:
    pass
