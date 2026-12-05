# Classification Experiments

This repository contains Python scripts and experimental datasets for MNIST handwritten digit classification, waveform classification, and electrocardiogram (ECG) classification.

All Python scripts are provided in the `code/` directory, and the corresponding datasets are provided in the `data/` directory.

## 1. Requirements

Install the required Python libraries using the following command:

`pip install -r requirements.txt`

## 2. MNIST Classification

Handwritten digit classification using experimentally obtained conductance values and a logistic regression readout.

**Python script**

- `code/MNIST.py`

**Required data files**

- `data/train-images.idx3-ubyte`
- `data/train-labels.idx1-ubyte`

**Execution**

`python code/MNIST.py`

## 3. Waveform Classification

Sine and square waveform classification using different mask lengths with a fixed reservoir size of 40. For each mask length, the three trials with the lowest test NRMSE values are selected, and their NRMSE values are averaged.

**Python script**

- `code/Waveform_Classification.py`

**Required data files**

- `data/MaskLength1.xlsx`
- `data/MaskLength2.xlsx`
- `data/MaskLength4.xlsx`
- `data/MaskLength5.xlsx`
- `data/MaskLength8.xlsx`
- `data/MaskLength10.xlsx`
- `data/MaskLength20.xlsx`
- `data/MaskLength40.xlsx`

**Execution**

`python code/Waveform_Classification.py`

## 4. ECG Classification

Five-class ECG classification (N, S, V, F, and Q) with and without memristor-based reservoir processing.

### 4.1. ECG Classification with Memristor (No Hidden Layer)

ECG classification using memristor reservoir states and a logistic regression readout.

**Python script**

- `code/ECG_with_memristor_NoHidden.py`

**Required data files**

- `data/Masklength5_p1p1m1m1p1_Train.xlsx`
- `data/Masklength5_p1p1m1m1p1_Test.xlsx`
- `data/Masklength5_m1p1p1p1p1_Train.xlsx`
- `data/Masklength5_m1p1p1p1p1_Test.xlsx`
- `data/Masklength5_m1p1m1m1m1_Train.xlsx`
- `data/Masklength5_m1p1m1m1m1_Test.xlsx`

**Execution**

`python code/ECG_with_memristor_NoHidden.py`

### 4.2. ECG Classification with Memristor (One Hidden Layer)

ECG classification using memristor reservoir states and a multilayer perceptron (MLP) with one hidden layer of 100 neurons.

**Python script**

- `code/ECG_with_memristor_1Hidden.py`

**Required data files**

- `data/Masklength5_p1p1m1p1m1_Train.xlsx`
- `data/Masklength5_p1p1m1p1m1_Test.xlsx`
- `data/Masklength5_p1p1m1m1p1_Train.xlsx`
- `data/Masklength5_p1p1m1m1p1_Test.xlsx`
- `data/Masklength5_m1p1p1p1p1_Train.xlsx`
- `data/Masklength5_m1p1p1p1p1_Test.xlsx`
- `data/Masklength5_m1p1m1p1m1_Train.xlsx`
- `data/Masklength5_m1p1m1p1m1_Test.xlsx`

**Execution**

`python code/ECG_with_memristor_1Hidden.py`

### 4.3. ECG Classification without Memristor

Baseline ECG classification using the original input voltage signals without memristor-based reservoir processing. Two classifiers are evaluated: logistic regression and an MLP with one hidden layer of 100 neurons.

**Python script**

- `code/ECG_without_memristor_Hidden01.py`

**Required data files**

- `data/Voltage_Train.csv`
- `data/Voltage_Test.csv`

**Execution**

`python code/ECG_without_memristor_Hidden01.py`

## 5. Execution Environment

The Python scripts are designed to run in both Google Colab and local Python environments. For local execution, run the commands from the root directory of this repository after installing the required libraries.
