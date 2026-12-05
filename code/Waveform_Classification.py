import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from urllib.request import urlretrieve
from sklearn.linear_model import LinearRegression


# 1. Experimental settings

DEVICE = "J5"
MASK_LIST = [1, 2, 4, 5, 8, 10, 20, 40]

POINTS_PER_WAVE = 8
NUM_WAVEFORMS = 50
RESERVOIR_SIZE = 40
TRAIN_WAVEFORMS = 25
TOP_K = 3

CURRENT_COL = f"{DEVICE} Current (nA)"
LABEL_COL = "label"

BASE_URL = (
    "https://raw.githubusercontent.com/"
    "001J001/ECG_classification/main/data/"
)

BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

DATA_DIR = BASE_DIR / "data"


# 2. Download data from GitHub

def prepare_data():

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for M in MASK_LIST:

        filename = f"MaskLength{M}.xlsx"
        file_path = DATA_DIR / filename

        if not file_path.exists():

            print(f"Downloading {filename}...")

            temp_path = file_path.with_suffix(".xlsx.part")

            try:
                urlretrieve(BASE_URL + filename, temp_path)
                temp_path.replace(file_path)

            finally:
                if temp_path.exists():
                    temp_path.unlink()

    print("Data preparation completed.")


# 3. Extract reservoir states

def extract_features(df, M):

    data = df[[CURRENT_COL, LABEL_COL]].dropna()

    current = data[CURRENT_COL].to_numpy(dtype=float)

    labels = (
        data[LABEL_COL]
        .astype(str)
        .str.strip()
        .str.lower()
        .to_numpy()
    )

    N = RESERVOIR_SIZE // M

    total_points = NUM_WAVEFORMS * POINTS_PER_WAVE
    block_length = total_points * M

    # Separate signal blocks using wash periods
    signal = labels != "wash"

    boundaries = np.flatnonzero(
        np.diff(np.r_[False, signal, False])
    ).reshape(-1, 2)

    # Select valid repetition blocks
    blocks = [
        (current[start:end], labels[start:end])
        for start, end in boundaries
        if end - start == block_length
    ][:N]

    if len(blocks) < N:
        raise ValueError("Insufficient valid repetition blocks.")

    # Combine reservoir states (M × N = 40)
    X = np.concatenate([
        values.reshape(total_points, M)
        for values, _ in blocks
    ], axis=1)

    L = np.concatenate([
        block_labels.reshape(total_points, M)
        for _, block_labels in blocks
    ], axis=1)

    # Remove invalid samples
    valid = (
        (L == L[:, :1]).all(axis=1)
        & np.isin(L[:, 0], ["sin", "square"])
        & np.isfinite(X).all(axis=1)
    )

    # Sine = 0, Square = 1
    y = (L[:, 0] == "square").astype(float)

    wave_ids = np.arange(total_points) // POINTS_PER_WAVE

    return X[valid], y[valid], wave_ids[valid]


# 4. Linear readout and NRMSE calculation

def calculate_nrmse(df, M):

    X, y, wave_ids = extract_features(df, M)

    # First 25 waveforms: training
    # Last 25 waveforms: testing
    train = wave_ids < TRAIN_WAVEFORMS
    test = wave_ids >= TRAIN_WAVEFORMS

    if not train.any() or not test.any():
        return np.nan

    X_train, y_train = X[train], y[train]
    X_test, y_test = X[test], y[test]

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = np.mean((y_pred - y_test) ** 2)
    variance = np.mean((y_test - y_test.mean()) ** 2)

    if variance == 0:
        return np.nan

    return np.sqrt(mse / variance)


# 5. Main analysis

def main():

    prepare_data()

    summary = []

    for M in MASK_LIST:

        file_path = DATA_DIR / f"MaskLength{M}.xlsx"
        trial_results = []

        with pd.ExcelFile(file_path, engine="openpyxl") as excel:

            trials = [
                sheet for sheet in excel.sheet_names
                if re.match(
                    r"^trial[\s_-]*\d+",
                    sheet.strip(),
                    re.IGNORECASE
                )
            ]

            trials.sort(
                key=lambda s: (
                    int(re.search(r"\d+", s).group()),
                    s.lower()
                )
            )

            # Evaluate all trials
            for trial in trials:

                try:
                    df = pd.read_excel(excel, sheet_name=trial)
                    nrmse = calculate_nrmse(df, M)

                    if np.isfinite(nrmse):
                        trial_results.append((trial, nrmse))

                except (ValueError, KeyError, TypeError) as e:
                    print(f"Skipped M={M}, {trial}: {e}")

        # Select the three lowest NRMSE values
        best_trials = sorted(
            trial_results,
            key=lambda x: x[1]
        )[:TOP_K]

        print(f"\nMask length = {M}")

        for rank, (trial, nrmse) in enumerate(best_trials, 1):
            print(f"Rank {rank}: {trial}, NRMSE = {nrmse:.6f}")

        if len(best_trials) == TOP_K:

            mean_nrmse = np.mean([
                nrmse for _, nrmse in best_trials
            ])

            print(f"Mean NRMSE = {mean_nrmse:.6f}")

        else:
            mean_nrmse = np.nan
            print("Insufficient valid trials.")

        summary.append({
            "Mask Length": M,
            "Mean NRMSE": mean_nrmse
        })

    # 6. Print summary

    summary_df = pd.DataFrame(summary)

    print("\nMean NRMSE of the Best Three Trials")
    print(summary_df.to_string(index=False))

    # 7. Plot mask length vs. mean NRMSE

    plt.figure(figsize=(8, 5))

    plt.plot(
        summary_df["Mask Length"],
        summary_df["Mean NRMSE"],
        marker="o",
        linewidth=2
    )

    plt.xticks(MASK_LIST)
    plt.xlabel("Mask Length (M)")
    plt.ylabel("Mean NRMSE")
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        BASE_DIR / f"{DEVICE}_Mask_Length_NRMSE.png",
        dpi=300,
        bbox_inches="tight"
    )

    if plt.get_backend().lower() != "agg":
        plt.show()

    plt.close()


if __name__ == "__main__":
    main()
