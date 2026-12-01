# Linear Regression — Hồi quy Tuyến tính OLS (`docs/LinearRegression.md`)

## 1. Purpose — Mục đích

`Linear Regression` là mô hình cơ sở (baseline) tuyến tính, dùng để kiểm tra MLP có thực sự cần tính phi tuyến hay không. Mô hình hồi quy `log1p(SalePrice)` theo `301` đặc trưng bằng phương pháp bình phương tối thiểu thông thường (OLS).

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `X_train_scaled` `(1168, 301)`, `y_train` | Toàn bộ Train (không cần Validation) |
| `config.yaml -> baseline_models.linear_regression` | `fit_intercept: true` |

### Output

| Thành phần | Mô tả |
|---|---|
| `models/linear_regression.pkl` | `301` hệ số + 1 intercept (`302` tham số) |

## 3. How to do — Cơ sở toán học

$$\hat{\boldsymbol\beta} = \arg\min_{\beta}\|\mathbf{y} - \mathbf{X}\boldsymbol\beta\|_2^2 = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}, \qquad \hat y = \beta_0 + \sum_j\beta_j x_j$$

`scikit-learn` giải bằng SVD (`lstsq`) nên vẫn có nghiệm khi $\mathbf{X}^\top\mathbf{X}$ suy biến; `tests/test_lab04.py::test_06` kiểm chứng nghiệm khớp `np.linalg.lstsq`. **Lưu ý:** các cột one-hot của một biến cộng lại bằng 1 (đa cộng tuyến hoàn hảo với intercept), nên hệ số của từng mức không có ý nghĩa diễn giải riêng; chỉ dự đoán là xác định duy nhất.

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

| Tập | MSE | RMSE | MAE | MAPE | R² | Max_Error |
|---|---:|---:|---:|---:|---:|---:|
| Train (`1168`) | 301,773,736 | $17,372 | $10,986 | 6.38% | 0.9494 | $190,188 |
| Test (`292`) | 524,508,114 | $22,902 | $15,076 | 9.22% | 0.9316 | $119,187 |

- **Test:** R² cao nhất (`0.9316`), RMSE/MAE thấp nhất (`$22,902` / `$15,076`), `Max_Error` thấp nhất (`$119,187`); RMSLE `0.1321` sát MLP.
- **5-Fold CV:** `CV R² = 0.3514 ± 0.8194`, `CV RMSE = $53,026`, `CV RMSLE = 0.1659 ± 0.0254`. R² trung bình thấp nhất và độ lệch chuẩn lớn nhất vì ở fold 3 mô hình dự đoán $2,013,669 cho căn `Id 1299` (giá thật $160,000, `GrLivArea` 5.642 ft²): hàm tuyến tính ngoại suy không bị chặn nên sai số bùng nổ khi gặp ngoại lai.
- **Thời gian:** huấn luyện `0.0238s`, dự đoán `0.0002s` — nhanh nhất.
- **Chẩn đoán phần dư (log1p):** `AIC = -1,664.4`, `BIC = -135.4`, `F = 49.36`, `Adj R² (log) = 0.9258`, `Durbin-Watson = 2.039`, `Jarque-Bera = 6,114`, `skew = -0.95`, `kurtosis = 14.05`.
- Kết hợp lại: Linear Regression rất mạnh trên Test nhưng kém ổn định trước ngoại lai; không nên kết luận nó "tốt nhất" chỉ từ một lần chia Test.

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Số đặc trưng | Vai trò |
|---|---:|---:|---|
| Train | `1168` | `301` | Huấn luyện |
| Test | `292` | `301` | Đánh giá cuối (khóa kín tới bước đánh giá) |
