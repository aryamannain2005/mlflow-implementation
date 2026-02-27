# MLflow Implementation

This project demonstrates a comprehensive implementation of MLflow for machine learning experiment tracking and model management.

## Overview

This implementation showcases the key features of MLflow including:
- Experiment tracking
- Parameter and metric logging
- Model logging and versioning
- Artifact management
- Model loading and inference

## Features

### 1. Experiment Setup
- Creates an MLflow experiment for tracking multiple runs
- Configures tracking URI for local or remote storage

### 2. Model Training with Tracking
- **Logistic Regression**: Trains a logistic regression model on the Iris dataset
- **Random Forest**: Trains a random forest classifier with hyperparameter tuning
- Logs all parameters, metrics, and models automatically

### 3. Metrics Logged
- Accuracy
- Precision
- Recall
- F1 Score

### 4. Hyperparameter Tuning
- Demonstrates tracking multiple runs with different hyperparameters
- Compares model performance across different configurations

### 5. Model Management
- Saves trained models in MLflow format
- Demonstrates loading and using logged models for inference
- Stores feature importance as artifacts

## Installation

```bash
pip install mlflow scikit-learn pandas numpy
```

## Usage

1. Run the MLflow implementation:
```bash
python mlflow_implementation.py
```

2. View the MLflow UI:
```bash
mlflow ui
```

3. Open your browser and navigate to:
```
http://localhost:5000
```

## Project Structure

```
.
├── mlflow_implementation.py  # Main implementation file
├── README.md                  # This file
└── mlruns/                    # MLflow tracking directory (created after running)
```

## MLflow Dashboard

The MLflow UI provides:
- Comparison of different runs
- Visualization of metrics over time
- Model versioning and registry
- Artifact storage and retrieval

## Dataset

This implementation uses the Iris dataset from scikit-learn, which includes:
- 150 samples
- 4 features (sepal length, sepal width, petal length, petal width)
- 3 classes (setosa, versicolor, virginica)

## Author

Aryaman Nain

## License

MIT License
