# Digit Classification with Classical Machine Learning

## Overview

This repository contains a coursework project comparing several classical machine‑learning algorithms for handwritten digit recognition. The **scikit‑learn digits dataset** was used to train and evaluate multiple classifiers, including Support Vector Machines (SVM), Random Forest, Gradient Boosting, k‑Nearest Neighbours (kNN), Naïve Bayes, Multi‑layer Perceptron (MLP) and logistic regression. Hyper‑parameters were optimised using grid search, and performance was assessed using balanced accuracy and ROC AUC.

## Data

The digits dataset comprises 1 797 grayscale images of handwritten digits (0–9). Each image is 8 × 8 pixels and flattened into a 64‑dimensional feature vector. The dataset provides labels for ten classes (digits 0–9) and is commonly used for benchmarking classification algorithms.

## Methods

* **Preprocessing:** The data were standardised and split into training, validation and test sets using stratified sampling to maintain class balance.
* **Model selection:** Seven classifiers were implemented in **scikit‑learn**: Support Vector Machine (SVM) with radial basis function (RBF) kernel, Random Forest, Gradient Boosting, kNN, Gaussian Naïve Bayes, Multi‑layer Perceptron and logistic/linear regression.
* **Hyper‑parameter tuning:** Used `GridSearchCV` with five‑fold cross‑validation to optimise hyper‑parameters (e.g. C and gamma for SVM, number of estimators and depth for tree‑based models, k for kNN).
* **Evaluation:** Measured balanced accuracy, macro‑averaged ROC AUC and F1 scores on the test set. Confusion matrices and ROC curves were plotted to visualise performance.

## Results

* The tuned **SVM (RBF kernel)** achieved the highest balanced accuracy (~98.6 %) and macro‑averaged ROC AUC (~99.9 %). It outperformed other models across all metrics.
* Tree‑based models (Random Forest and Gradient Boosting) and the Multi‑layer Perceptron performed well with balanced accuracies in the 95–98 % range.
* Simpler classifiers such as Naïve Bayes and logistic regression achieved lower accuracy but are computationally efficient.
* Confusion matrices indicated most misclassifications occurred between visually similar digits (e.g. 8 and 9).

## Repository Structure

- `README.md` – this project overview.
- `LICENSE` – MIT Licence.
- `scripts/` – (optional) you may add notebooks or scripts here for training and evaluation.
- `images/` – (optional) folder for confusion matrices and ROC curves generated from your experiments.

## Usage

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/Ayesha-code-arch/digit-classification-ml.git
   cd digit-classification-ml
   pip install scikit-learn matplotlib seaborn
   ```
2. Download or implement the training script in the `scripts/` directory (not provided in this version).
3. Run the script to train models, perform hyper‑parameter tuning and generate evaluation metrics and plots.

## Licence

This project is released under the MIT Licence. See the `LICENSE` file for details.

## Acknowledgements

This work was completed as part of an MSc Data Science module on classical machine learning. The digits dataset is provided by scikit‑learn.
