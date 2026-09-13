import pytest
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.model_pipeline import train_and_evaluate

def test_pipeline_execution(tmp_path):
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    csv_path = os.path.join(base_dir, 'dataset', 'diabetes.csv')
    assert os.path.exists(csv_path)
    
    model, scaler, metrics = train_and_evaluate(csv_path, str(tmp_path))
    
    assert metrics['accuracy'] >= 0.75
    assert metrics['roc_auc'] >= 0.80
    assert os.path.exists(tmp_path / 'model.pkl')
    assert os.path.exists(tmp_path / 'scaler.pkl')
