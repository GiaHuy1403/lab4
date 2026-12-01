"""
Bộ kiểm thử đơn vị tự động (`tests/test_lab04.py`) cho dự án LAB04: MLP Regression — Ames House Prices.
Chạy trên DỮ LIỆU THẬT (data/raw/train.csv). Kiểm định 8 chốt chặn chất lượng:
1. Nạp dữ liệu gốc (1460 x 81, 36 đặc trưng số + 43 phân loại, 7.829 ô thiếu, 0 trùng lặp).
2. Chống rò rỉ dữ liệu (bộ chuẩn hóa chỉ fit trên 1.168 mẫu Train; trung bình khác trung bình toàn bộ dữ liệu).
3. Forward/Backprop của NumpyMLP (đếm tham số, loss giảm, Dropout tắt khi suy luận).
4. Random Forest max_features="sqrt" bằng int(sqrt(n_features)).
5. Chỉ số hồi quy (MSE, RMSE, MAE, MAPE, R², Max Error) và chẩn đoán phần dư (LL, AIC, BIC, Durbin-Watson).
6. Linear Regression khớp nghiệm bình phương tối thiểu giải bằng đại số tuyến tính (lstsq).
7. Decision Tree tôn trọng max_depth và chỉ dự đoán các giá trị lá nằm trong miền y_train.
8. K-Fold không rò rỉ theo từng fold, phủ đủ mẫu đúng một lần; điều chuẩn L2 làm giảm chuẩn trọng số.
"""
import copy
import unittest

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from src.data_loader import inspect_dataset, load_housing_dataframe
from src.evaluate import compute_regression_metrics
from src.model import NumpyMLP, build_baselines
from src.model_summary import compute_residual_diagnostics
from src.preprocess import fit_transform_fold, prepare_splits, verify_no_data_leakage
from src.utils import load_config


class TestLab04RegressionPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()
        cls.df, cls.source_info = load_housing_dataframe(cls.config)
        cls.s = prepare_splits(cls.df, cls.config)

    def test_01_dataset_integrity(self) -> None:
        """Kiểm định Ames Housing có đúng 1460 x 81, 36 đặc trưng số, 43 phân loại, 7829 ô thiếu, 0 trùng lặp."""
        info = inspect_dataset(self.df, self.config)
        self.assertEqual(self.df.shape, (1460, 81))
        self.assertEqual((info["n_numeric_features"], info["n_categorical_features"]), (36, 43))
        self.assertEqual(info["total_missing_values"], 7829)
        self.assertEqual(info["duplicate_records"], 0)
        self.assertGreater(self.df["SalePrice"].min(), 0)            # MAPE không chia cho 0

    def test_02_anti_data_leakage(self) -> None:
        """Kiểm định bộ chuẩn hóa chỉ fit trên Train (1168 mẫu), không nhìn thấy Test (292 mẫu)."""
        s = self.s
        audit = verify_no_data_leakage(s["preprocessor"], s["info"]["n_train"])
        self.assertTrue(audit["leakage_free_verified"])
        self.assertEqual((audit["scaler_samples_seen"], s["info"]["n_test"]), (1168, 292))
        sc = s["preprocessor"].named_transformers_["num"].named_steps["sc"]
        cols = s["X_train_raw"].select_dtypes("number").columns.tolist(); j = cols.index("GrLivArea")
        self.assertAlmostEqual(sc.mean_[j], s["X_train_raw"]["GrLivArea"].mean(), places=6)
        self.assertNotAlmostEqual(sc.mean_[j], self.df["GrLivArea"].mean(), places=3)    # khác trung bình của TOÀN BỘ dữ liệu
        self.assertEqual(s["X_train_scaled"].shape[1], s["X_test_scaled"].shape[1])
        self.assertFalse(np.isnan(s["X_test_scaled"]).any())

    def test_03_numpy_mlp_forward_and_param_count(self) -> None:
        """Kiểm định NumpyMLP (13 -> 8 -> 4 -> 1): đúng số tham số, loss giảm, Dropout tắt khi predict."""
        cfg = copy.deepcopy(self.config); cfg["mlp_model"].update(epochs=15, learning_rate=0.01, batch_size=16)
        mlp = NumpyMLP(13, [8, 4], cfg)
        self.assertEqual(mlp.n_parameters, 13 * 8 + 8 + 8 * 4 + 4 + 4 * 1 + 1)
        rng = np.random.RandomState(42); X = rng.randn(60, 13); y = 12.0 + 0.5 * X[:, 0] - 0.3 * X[:, 1]
        mlp.fit(X[:40], y[:40], X[40:], y[40:])
        self.assertLess(mlp.history[-1]["loss"], mlp.history[0]["loss"])
        self.assertTrue(np.allclose(mlp.predict(X[:5]), mlp.predict(X[:5])))
        self.assertEqual(mlp.predict(X).shape, (60,))

    def test_04_random_forest_sqrt_max_features(self) -> None:
        """Kiểm định Random Forest lấy đúng int(sqrt(n_features)) đặc trưng mỗi lần chia (max_features='sqrt')."""
        n_feat = self.s["X_train_scaled"].shape[1]
        rf = build_baselines(self.config)["Random Forest"]; rf.set_params(n_estimators=5)
        rf.fit(self.s["X_train_scaled"][:200], self.s["y_train"][:200])
        self.assertEqual(len(rf.estimators_), 5)
        self.assertEqual(rf.estimators_[0].max_features_, int(np.sqrt(n_feat)))

    def test_05_metrics_and_residual_diagnostics(self) -> None:
        """Kiểm định chỉ số hồi quy (MSE, RMSE, MAE, MAPE, R2, Max_Error) và chẩn đoán phần dư (LL, AIC, BIC, DW)."""
        y = np.array([100_000.0, 200_000.0, 300_000.0, 400_000.0])
        m = compute_regression_metrics(y, y * 1.1)
        self.assertAlmostEqual(m["MAPE"], 10.0, places=6); self.assertAlmostEqual(m["MAE"], 25_000.0, places=4)
        self.assertAlmostEqual(m["Max_Error"], 40_000.0, places=4); self.assertAlmostEqual(m["RMSE"] ** 2, m["MSE"], places=2)
        perfect = compute_regression_metrics(y, y)
        self.assertEqual((perfect["MSE"], perfect["R2"], perfect["RMSLE"]), (0.0, 1.0, 0.0))
        e = np.random.RandomState(0).normal(0, 0.1, 500)
        d = compute_residual_diagnostics(e, n_params=10)
        s2 = float((e ** 2).mean()); ll = -250 * (np.log(2 * np.pi) + np.log(s2) + 1)
        self.assertAlmostEqual(d["Log_Likelihood"], ll, places=6); self.assertAlmostEqual(d["AIC"], 2 * 10 - 2 * ll, places=6)
        self.assertAlmostEqual(d["BIC"], 10 * np.log(500) - 2 * ll, places=6); self.assertTrue(1.7 < d["Durbin_Watson"] < 2.3)

    def test_06_linear_regression_matches_least_squares(self) -> None:
        """Kiểm định Linear Regression khớp nghiệm OLS giải bằng np.linalg.lstsq (có intercept)."""
        rng = np.random.RandomState(1); X = rng.randn(80, 5); y = 3 + X @ np.array([1.5, -2.0, 0.5, 0.0, 4.0]) + rng.normal(0, .1, 80)
        beta = np.linalg.lstsq(np.c_[np.ones(80), X], y, rcond=None)[0]
        lr = LinearRegression().fit(X, y)
        self.assertTrue(np.allclose(lr.coef_, beta[1:], atol=1e-8)); self.assertAlmostEqual(lr.intercept_, beta[0], places=8)
        lr2 = build_baselines(self.config)["Linear Regression"].fit(self.s["X_train_scaled"], self.s["y_train"])
        self.assertAlmostEqual(float(np.mean(lr2.predict(self.s["X_train_scaled"]))), float(self.s["y_train"].mean()), places=6)

    def test_07_decision_tree(self) -> None:
        """Kiểm định Decision Tree: độ sâu <= max_depth và dự đoán nằm trong miền giá trị của y_train."""
        dt = build_baselines(self.config)["Decision Tree"].fit(self.s["X_train_scaled"], self.s["y_train"])
        self.assertLessEqual(dt.get_depth(), self.config["baseline_models"]["decision_tree"]["max_depth"])
        p = dt.predict(self.s["X_test_scaled"])
        self.assertTrue(p.min() >= self.s["y_train"].min() and p.max() <= self.s["y_train"].max())
        self.assertLessEqual(len(np.unique(p)), dt.get_n_leaves())

    def test_08_tuning_kfold_and_regularization(self) -> None:
        """Kiểm định K-Fold không rò rỉ theo fold, phủ mẫu đúng một lần, và L2 làm giảm chuẩn trọng số MLP."""
        X_raw = self.s["X_train_raw"]; kf = KFold(5, shuffle=True, random_state=42); seen = []
        for tr, va in kf.split(X_raw):
            Xtr, Xva = fit_transform_fold(X_raw.iloc[tr], X_raw.iloc[va], self.config); seen += list(va)
            self.assertEqual(Xtr.shape[1], Xva.shape[1]); self.assertEqual(len(Xtr), len(tr))
        self.assertEqual(sorted(seen), list(range(len(X_raw))))
        norms = {}
        for l2 in (0.0, 0.05):
            cfg = copy.deepcopy(self.config); cfg["mlp_model"].update(epochs=20, l2_lambda=l2)
            m = NumpyMLP(self.s["X_train_sub"].shape[1], [16], cfg).fit(self.s["X_train_sub"], self.s["y_train_sub"], self.s["X_val_scaled"], self.s["y_val"])
            norms[l2] = sum(np.linalg.norm(w) for w, _ in m.weights())
        self.assertLess(norms[0.05], norms[0.0])


if __name__ == "__main__":
    unittest.main()
