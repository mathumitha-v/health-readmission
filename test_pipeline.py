"""
Unit tests — Patient Readmission ML Pipeline
Run: pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
import numpy as np
import pandas as pd
from pipeline import generate_patient_data, preprocess


class TestDataGeneration:
    def setup_method(self):
        self.df = generate_patient_data(n=800, seed=0)

    def test_shape(self):
        assert self.df.shape[0] == 800
        assert "readmitted_30d" in self.df.columns

    def test_no_nulls(self):
        assert self.df.isnull().sum().sum() == 0

    def test_age_bounds(self):
        assert self.df["age"].between(18, 90).all()

    def test_binary_target(self):
        assert set(self.df["readmitted_30d"].unique()).issubset({0, 1})

    def test_readmission_rate_realistic(self):
        rate = self.df["readmitted_30d"].mean()
        assert 0.15 < rate < 0.60, f"Unexpected rate: {rate:.3f}"

    def test_categorical_values(self):
        valid_hba1c = {"Normal", "Abnormal", "Not measured"}
        assert set(self.df["hba1c_result"].unique()).issubset(valid_hba1c)

    def test_los_positive(self):
        assert (self.df["length_of_stay"] >= 1).all()


class TestPreprocessing:
    def setup_method(self):
        self.df = generate_patient_data(n=800, seed=1)
        res = preprocess(self.df)
        self.X_tr, self.X_te, self.y_tr, self.y_te = res[0], res[1], res[2], res[3]
        self.X_tr_s, self.X_te_s = res[4], res[5]
        self.feat_names = res[6]

    def test_split_sizes(self):
        total = len(self.X_tr) + len(self.X_te)
        assert total == 800

    def test_no_target_in_features(self):
        assert "readmitted_30d" not in self.feat_names

    def test_scaled_mean_near_zero(self):
        col_means = np.abs(self.X_tr_s.mean(axis=0))
        assert np.all(col_means < 0.1)

    def test_scaled_std_near_one(self):
        col_stds = self.X_tr_s.std(axis=0)
        assert np.all(np.abs(col_stds - 1) < 0.15)

    def test_stratified_split(self):
        tr_rate = self.y_tr.mean()
        te_rate = self.y_te.mean()
        assert abs(tr_rate - te_rate) < 0.05


class TestModelOutputShape:
    """Smoke tests: models produce correct-shaped outputs."""
    def setup_method(self):
        from sklearn.linear_model import LogisticRegression
        self.df = generate_patient_data(n=400, seed=2)
        res = preprocess(self.df)
        X_tr_s, X_te_s, y_tr = res[4], res[5], res[2]
        self.X_te_s = X_te_s
        self.n_test = len(X_te_s)
        self.model = LogisticRegression(max_iter=500)
        self.model.fit(X_tr_s, y_tr)

    def test_predict_proba_shape(self):
        prob = self.model.predict_proba(self.X_te_s)
        assert prob.shape == (self.n_test, 2)

    def test_probabilities_in_range(self):
        prob = self.model.predict_proba(self.X_te_s)[:, 1]
        assert (prob >= 0).all() and (prob <= 1).all()

    def test_predictions_binary(self):
        pred = self.model.predict(self.X_te_s)
        assert set(pred).issubset({0, 1})
