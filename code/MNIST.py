import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from urllib.request import urlretrieve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, ConfusionMatrixDisplay


# 1. Download data from GitHub if not available locally

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "001J001/ECG_classification/main/data/"
)

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "train-images.idx3-ubyte",
    "train-labels.idx1-ubyte"
]

for filename in FILES:
    file_path = DATA_DIR / filename
    if not file_path.exists():
        urlretrieve(BASE_URL + filename, file_path)

print("Data ready.")


# 2. Load MNIST data

with open(DATA_DIR / FILES[0], "rb") as f:
    images = np.frombuffer(
        f.read(), dtype=np.uint8, offset=16
    ).reshape(-1, 28, 28)

with open(DATA_DIR / FILES[1], "rb") as f:
    labels = np.frombuffer(
        f.read(), dtype=np.uint8, offset=8
    ).astype(np.int64)


# 3. Conductance lookup table

PATTERN_AVG = {
    "0000": 0.109061,
    "0001": 0.410843,
    "0010": 0.490593,
    "0011": 0.708014,
    "0100": 0.330047,
    "0101": 0.598175,
    "0110": 0.670355,
    "0111": 0.883609,
    "1000": 0.260557,
    "1001": 0.550218,
    "1010": 0.622311,
    "1011": 0.835573,
    "1100": 0.455644,
    "1101": 0.717777,
    "1110": 0.787005,
    "1111": 0.990308
}


# 4. Image to conductance waveform

def image_to_conductance(img):

    coords = np.argwhere(img > 0)

    if coords.size == 0:
        resized = np.zeros((20, 22), dtype=np.uint8)

    else:
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        cropped = img[y_min:y_max+1, x_min:x_max+1]

        resized = cv2.resize(
            cropped,
            (22, 20),
            interpolation=cv2.INTER_AREA
        )

    binary = (resized >= 128).astype(np.uint8)
    segments = binary.reshape(110, 4)

    waveform = [
        PATTERN_AVG["".join(map(str, segment))]
        for segment in segments
    ]

    return np.array(waveform, dtype=np.float32)


# 5. Select 2200 samples per class from the official MNIST training set

rng = np.random.default_rng(42)

selected_idx = np.concatenate([
    rng.choice(
        np.where(labels == cls)[0],
        size=2200,
        replace=False
    )
    for cls in range(10)
])

rng.shuffle(selected_idx)

X = np.array([
    image_to_conductance(img)
    for img in images[selected_idx]
])

y = labels[selected_idx]


# 6. Train/Test split (2000 training and 200 test samples per class)

rng = np.random.default_rng(42)

train_idx = []
test_idx = []

for cls in range(10):

    cls_idx = np.where(y == cls)[0]

    test = rng.choice(
        cls_idx,
        size=200,
        replace=False
    )

    train = np.setdiff1d(cls_idx, test)

    train_idx.extend(train)
    test_idx.extend(test)

rng.shuffle(train_idx)
rng.shuffle(test_idx)

X_train = X[train_idx]
y_train = y[train_idx]

X_test = X[test_idx]
y_test = y[test_idx]


# 7. Logistic regression readout

model = LogisticRegression(
    C=1.0,
    solver="lbfgs",
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)


# 8. Evaluation

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
loss = log_loss(y_test, y_prob)

print("Train size:", len(y_train))
print("Test size:", len(y_test))
print(f"Test loss: {loss:.6f}")
print(f"Test accuracy: {acc * 100:.2f}%")


# 9. Confusion matrices

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

plt.title("Confusion Matrix")
plt.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    normalize="true",
    values_format=".2f",
    cmap="YlOrBr"
)

plt.title("Normalized Confusion Matrix")
plt.savefig(RESULTS_DIR / "confusion_matrix_normalized.png", dpi=300, bbox_inches="tight")
plt.show()
plt.close()
