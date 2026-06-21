import os
import sys
# Ensure current directory is in python search path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def build_preprocessing_pipeline(categorical_cols, numerical_cols):
    """
    Creates a ColumnTransformer for preprocessing numerical and categorical features.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )
    return preprocessor

def evaluate_model(y_true, y_pred, y_prob):
    """
    Calculates key classification metrics.
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_prob)
    }

def train_and_evaluate(data_path=None):
    """
    Main training function: loads data, splits it, trains multiple models, and returns them with evaluations.
    """
    # Load dataset
    if data_path is None or not os.path.exists(data_path):
        from data_generator import generate_churn_data
        print("Data file not found. Generating fresh synthetic data...")
        df = generate_churn_data()
    else:
        df = pd.read_csv(data_path)
        
    # Separate features and target
    X = df.drop(columns=['customer_id', 'churn'])
    y = df['churn']
    
    # Identify feature types
    categorical_cols = ['contract_type', 'internet_service', 'payment_method']
    numerical_cols = ['tenure_months', 'monthly_charges', 'total_charges', 'support_calls']
    
    # Split into train and test sets (80/20)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Define candidate models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=6),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100, max_depth=10)
    }
    
    preprocessor = build_preprocessing_pipeline(categorical_cols, numerical_cols)
    
    results = {}
    best_model_name = None
    best_roc_auc = -1
    trained_pipelines = {}
    
    print("\n--- Model Training & Evaluation ---")
    for name, model in models.items():
        # Create pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        trained_pipelines[name] = pipeline
        
        # Predict on test set
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1] # Probability of churn (class 1)
        
        # Evaluate
        metrics = evaluate_model(y_test, y_pred, y_prob)
        results[name] = {
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_prob
        }
        
        print(f"\n{name} Results:")
        for metric_name, val in metrics.items():
            print(f"  {metric_name.capitalize():<10}: {val:.4f}")
            
        # Select best model based on ROC-AUC
        if metrics['roc_auc'] > best_roc_auc:
            best_roc_auc = metrics['roc_auc']
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} (ROC-AUC: {best_roc_auc:.4f})")
    
    return {
        'trained_pipelines': trained_pipelines,
        'best_model_name': best_model_name,
        'results': results,
        'X_test': X_test,
        'y_test': y_test
    }

if __name__ == "__main__":
    # Test script standalone
    project_dir = r"C:\Users\harsh\.gemini\antigravity\scratch\customer_churn_project"
    csv_path = os.path.join(project_dir, "churn_data.csv")
    train_and_evaluate(csv_path)
