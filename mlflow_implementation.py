"""
MLflow Implementation in Python
This script demonstrates the key features of MLflow for experiment tracking,
model logging, and model registry.
"""

# First, install MLflow if not already installed:
# pip install mlflow scikit-learn pandas numpy

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.datasets import load_iris
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. SETTING UP MLFLOW
# ============================================

# Set the experiment name
mlflow.set_experiment("Iris_Classification_Experiment")

# Optional: Set tracking URI (for remote server)
# mlflow.set_tracking_uri("http://localhost:5000")

print("MLflow Tracking URI:", mlflow.get_tracking_uri())
print("Experiment Name: Iris_Classification_Experiment")
print("=" * 50)

# ============================================
# 2. LOAD AND PREPARE DATA
# ============================================

# Load the Iris dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print("=" * 50)

# ============================================
# 3. MLFLOW EXPERIMENT TRACKING - LOGISTIC REGRESSION
# ============================================

print("\n--- Running Logistic Regression Experiment ---")

# Start an MLflow run
with mlflow.start_run(run_name="Logistic_Regression_Run"):
    
    # Define hyperparameters
    C = 1.0
    max_iter = 100
    solver = 'lbfgs'
    
    # Log parameters
    mlflow.log_param("model_type", "LogisticRegression")
    mlflow.log_param("C", C)
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("solver", solver)
    
    # Train the model
    lr_model = LogisticRegression(C=C, max_iter=max_iter, solver=solver)
    lr_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = lr_model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    
    # Log the model
    mlflow.sklearn.log_model(lr_model, "logistic_regression_model")
    
    # Log additional artifacts (e.g., feature importance)
    feature_importance = pd.DataFrame({
        'feature': iris.feature_names,
        'importance': np.abs(lr_model.coef_[0])
    })
    feature_importance.to_csv('lr_feature_importance.csv', index=False)
    mlflow.log_artifact('lr_feature_importance.csv')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")

# ============================================
# 4. MLFLOW EXPERIMENT TRACKING - RANDOM FOREST
# ============================================

print("\n--- Running Random Forest Experiment ---")

with mlflow.start_run(run_name="Random_Forest_Run"):
    
    # Define hyperparameters
    n_estimators = 100
    max_depth = 5
    min_samples_split = 2
    
    # Log parameters
    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_param("min_samples_split", min_samples_split)
    
    # Train the model
    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42
    )
    rf_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = rf_model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("precision", precision)
    mlflow.log_metric("recall", recall)
    mlflow.log_metric("f1_score", f1)
    
    # Log the model
    mlflow.sklearn.log_model(rf_model, "random_forest_model")
    
    # Log feature importance as artifact
    feature_importance = pd.DataFrame({
        'feature': iris.feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    feature_importance.to_csv('rf_feature_importance.csv', index=False)
    mlflow.log_artifact('rf_feature_importance.csv')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")

# ============================================
# 5. HYPERPARAMETER TUNING WITH MLFLOW
# ============================================

print("\n--- Hyperparameter Tuning with MLflow ---")

# Test different values of n_estimators
for n_est in [50, 100, 150]:
    with mlflow.start_run(run_name=f"RF_n_estimators_{n_est}"):
        
        mlflow.log_param("n_estimators", n_est)
        mlflow.log_param("max_depth", 5)
        
        model = RandomForestClassifier(n_estimators=n_est, max_depth=5, random_state=42)
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        mlflow.log_metric("accuracy", accuracy)
        mlflow.sklearn.log_model(model, "model")
        
        print(f"n_estimators={n_est}: Accuracy={accuracy:.4f}")

# ============================================
# 6. LOADING A LOGGED MODEL
# ============================================

print("\n--- Loading and Using a Logged Model ---")

# Get the latest run
runs = mlflow.search_runs(experiment_names=["Iris_Classification_Experiment"])
latest_run_id = runs.iloc[0]['run_id']

# Load the model from the run
model_uri = f"runs:/{latest_run_id}/model"
loaded_model = mlflow.sklearn.load_model(model_uri)

# Make predictions with loaded model
sample_data = X_test.iloc[:5]
predictions = loaded_model.predict(sample_data)
print(f"Sample predictions: {predictions}")
print(f"Actual values: {y_test[:5]}")

# ============================================
# 7. MLFLOW UI INSTRUCTIONS
# ============================================

print("\n" + "=" * 50)
print("MLFLOW IMPLEMENTATION COMPLETE!")
print("=" * 50)
print("\nTo view the MLflow UI, run the following command:")
print("    mlflow ui")
print("\nThen open your browser and go to:")
print("    http://localhost:5000")
print("\nYou will see all logged experiments, runs, parameters,")
print("metrics, and artifacts in the MLflow dashboard.")
