# Decision Tree Regression — Cây Quyết định Hồi quy (`docs/DecisionTreeRegression.md`)

## 1. Purpose — Mục đích

`Decision Tree Regression` là mô hình phi tuyến dễ diễn giải: chia không gian đặc trưng thành các vùng bằng chuỗi câu hỏi "đặc trưng ≤ ngưỡng?" và dự đoán giá trung bình của mỗi vùng (lá).

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `X_train_scaled`, `y_train` | Toàn bộ Train |
| `config.yaml -> baseline_models.decision_tree` | `max_depth = 6`, `min_samples_split = 5`, `min_samples_leaf = 2` |

### Output

| Thành phần | Mô tả |
|---|---|
| `models/decision_tree.pkl` | Cây độ sâu thực tế `6`, `59` lá, `117` nút |

## 3. How to do — Cơ sở toán học

Tại mỗi nút, thuật toán CART chọn (đặc trưng $j$, ngưỡng $t$) làm giảm MSE nhiều nhất: $\arg\min_{j,t}\left[\frac{N_L}{N}\text{MSE}_L + \frac{N_R}{N}\text{MSE}_R\right]$; lá dự đoán trung bình $\bar y$ của các mẫu rơi vào đó. Dự đoán là **hàm hằng từng khúc**: trên Test cây chỉ cho `48` giá trị khác nhau (≤ `59` lá), và không bao giờ vượt miền giá trị của `y_train`. Độ sâu bị giới hạn bằng `max_depth` để tránh overfit.

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

| Tập | MSE | RMSE | MAE | MAPE | R² | Max_Error |
|---|---:|---:|---:|---:|---:|---:|
| Train (`1168`) | 648,171,649 | $25,459 | $17,882 | 10.14% | 0.8913 | $152,963 |
| Test (`292`) | 2,052,631,258 | $45,306 | $27,102 | 15.61% | 0.7324 | $304,141 |

- **Test:** yếu nhất ở RMSLE (`0.2077`), MAPE (`15.61%`) và R² (`0.7324`); khoảng cách Train–Test R² (`0.8913` → `0.7324`) lớn.
- **Đặc trưng chi phối:** `OverallQual` chiếm `62.2%` độ quan trọng, tiếp theo `GrLivArea` (`13.3%`) và `TotalBsmtSF` (`8.1%`).
- **5-Fold CV:** `CV R² = 0.6977 ± 0.0537`, `CV RMSE = $42,371`, `CV RMSLE = 0.2032 ± 0.0206`; độ lệch chuẩn R² nhỏ (`0.0537`) vì dự đoán bị chặn bởi giá trị lá, nhưng mức sai số trung bình cao.
- **Thời gian:** huấn luyện `0.0134s`.
- **Chẩn đoán phần dư (log1p):** `AIC = -1,167.1`, `BIC = -574.7`, `F = 21.98`, `Adj R² (log) = 0.8440`, `Durbin-Watson = 2.016`, `Jarque-Bera = 369`, `skew = -0.60`, `kurtosis = 5.48` (số tham số = số nút).

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Số đặc trưng | Vai trò |
|---|---:|---:|---|
| Train | `1168` | `301` | Huấn luyện |
| Test | `292` | `301` | Đánh giá cuối (khóa kín tới bước đánh giá) |
