# Random Forest Regression — Rừng Ngẫu nhiên (`docs/RandomForestRegression.md`)

## 1. Purpose — Mục đích

`Random Forest Regression` là mô hình tập hợp (ensemble) gồm `100` cây quyết định huấn luyện trên các mẫu bootstrap và các tập đặc trưng ngẫu nhiên, lấy trung bình dự đoán để giảm phương sai so với một cây đơn.

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `X_train_scaled`, `y_train` | Toàn bộ Train |
| `config.yaml -> baseline_models.random_forest` | `n_estimators = 100`, `max_depth = 10`, `min_samples_split = 4`, `min_samples_leaf = 2`, `max_features = "sqrt"` |

### Output

| Thành phần | Mô tả |
|---|---|
| `models/random_forest.pkl` | `100` cây, độ sâu trung bình `10.0` (tối đa `10`), tổng `35,448` nút |

## 3. How to do — Cơ sở toán học

$$\hat y(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x}), \qquad B = 100$$

Mỗi cây học trên một mẫu bootstrap; ở mỗi lần chia chỉ xét `int(sqrt(301)) = 17` đặc trưng ngẫu nhiên (`max_features = "sqrt"`, được kiểm bởi `tests/test_lab04.py::test_04`). Trung bình nhiều cây tương quan thấp làm giảm phương sai; dự đoán vẫn bị chặn bởi miền giá trị của `y_train`.

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

| Tập | MSE | RMSE | MAE | MAPE | R² | Max_Error |
|---|---:|---:|---:|---:|---:|---:|
| Train (`1168`) | 478,602,384 | $21,877 | $12,507 | 6.88% | 0.9198 | $261,632 |
| Test (`292`) | 1,457,618,279 | $38,179 | $20,047 | 11.72% | 0.8100 | $378,024 |

- **Test:** R² `0.8100`, RMSLE `0.1705` — tốt hơn Decision Tree nhưng kém MLP và Linear Regression; `Max_Error` cao nhất (`$378,024`) ở nhóm nhà giá rất cao bị dự đoán thấp (xem `actual_vs_predicted_all.png`).
- **5-Fold CV:** `CV R² = 0.8049 ± 0.0203`, `CV RMSE = $34,068`, `CV RMSLE = 0.1539 ± 0.0148`. Đây là mô hình **ổn định nhất** qua các fold (R² mỗi fold trong khoảng `0.770`–`0.823`) và có CV R² cao nhất, vì dự đoán bị chặn trước các căn ngoại lai.
- **Độ quan trọng đặc trưng:** `OverallQual` (0.0825), `GrLivArea` (0.0669), `ExterQual` (0.0484), `GarageCars` (0.0477), `TotalBsmtSF` (0.0455) (gộp các cột one-hot về biến gốc).
- **Thời gian:** huấn luyện `0.1735s`, dự đoán `0.0089s`.
- **Chẩn đoán phần dư (log1p):** `AIC = 68,806.1`, `BIC = 248,281.1`, `F = 41.96`, `Adj R² (log) = 0.9135`, `Durbin-Watson = 2.007`, `Jarque-Bera = 2,196`, `skew = -0.92`, `kurtosis = 9.46` (số tham số = tổng số nút `35,448`, chỉ tham khảo).

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Số đặc trưng | Vai trò |
|---|---:|---:|---|
| Train | `1168` | `301` | Huấn luyện |
| Test | `292` | `301` | Đánh giá cuối (khóa kín tới bước đánh giá) |
