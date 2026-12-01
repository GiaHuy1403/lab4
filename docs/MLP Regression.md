# MLP Regression — Mạng Nơ-ron Đa tầng (`docs/MLP Regression.md`)

## 1. Purpose — Mục đích

`MLP Regression` là **mô hình trọng tâm** của Lab04: mạng nơ-ron truyền thẳng nhiều tầng (`301 → 128 → 64 → 32 → 1`) học ánh xạ phi tuyến từ `301` đặc trưng của một căn nhà sang `log1p(SalePrice)`. Mô hình minh họa trọn vẹn nội dung Chương 5: nơ-ron, hàm kích hoạt `ReLU`, lan truyền thuận/ngược, `Adam`, điều chuẩn $L_2$, `Dropout` và `EarlyStopping`.

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `X_train_sub`, `y_train_sub` | `934` mẫu, `301` đặc trưng (đã impute/chuẩn hóa/one-hot), mục tiêu `log1p(SalePrice)` |
| `X_val_scaled`, `y_val` | `234` mẫu giám sát `EarlyStopping` |
| `config.yaml -> mlp_model` | `[128, 64, 32]`, Adam `lr = 0.001`, `l2_lambda = 0.001`, `dropout = 0.1`, `batch = 32`, `patience = 25` |

### Output

| Thành phần | Mô tả |
|---|---|
| `models/mlp_regression.npz` | Trọng số tốt nhất + `y_mean` |
| `ŷ` | `log1p` giá; đổi về USD bằng `expm1` |

### Cấu trúc tầng (`49,025` tham số)

| Layer | Shape | Act | Param # |
| :--- | ---: | ---: | ---: |
| hidden_layer_1 | (301 -> 128) | relu | 38,656 |
| dropout_1 | (dropout) | none | 0 |
| hidden_layer_2 | (128 -> 64) | relu | 8,256 |
| dropout_2 | (dropout) | none | 0 |
| hidden_layer_3 | (64 -> 32) | relu | 2,080 |
| dropout_3 | (dropout) | none | 0 |
| output_layer | (32 -> 1) | linear | 33 |

## 3. How to do — Cơ sở toán học

1. **Nơ-ron & tầng:** $z = \sum_i w_i x_i + b$, $a = f(z)$; cả tầng: $\mathbf{a}^{(l)} = \text{ReLU}(\mathbf{a}^{(l-1)}\mathbf{W}^{(l)} + \mathbf{b}^{(l)})$, $\text{ReLU}(z) = \max(0, z)$. Tầng ra là `Linear` vì đây là hồi quy.
2. **Hàm mất mát có điều chuẩn:** $\mathcal{L} = \frac{1}{N}\sum_i(y_i - \hat y_i)^2 + \lambda\sum_l\|\mathbf{W}^{(l)}\|_2^2$, $\lambda = 0.001$.
3. **Lan truyền ngược:** $\delta^{(L)} = 2(\hat y - y)/N$; $\delta^{(l)} = (\delta^{(l+1)}\mathbf{W}^{(l+1)\top}) \odot \mathbb{1}[z^{(l)} > 0] \odot \text{mask}$; $\partial\mathcal{L}/\partial\mathbf{W}^{(l)} = \mathbf{a}^{(l-1)\top}\delta^{(l)} + 2\lambda\mathbf{W}^{(l)}$ (trong mã dùng hệ số $\lambda$ cộng thẳng vào gradient, tương đương `weight_decay`).
4. **Adam:** $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$, $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$, cập nhật $\theta \leftarrow \theta - \eta\,\hat m_t/(\sqrt{\hat v_t} + \epsilon)$.
5. **Dropout** (`p = 0.1`, inverted) chỉ bật khi huấn luyện; **EarlyStopping** theo `val_loss`, khôi phục trọng số tốt nhất.
6. **Mục tiêu căn giữa:** mạng học $y - \bar y_{train\_sub}$ để đầu ra khởi tạo gần 0 không phải "leo" tới mức `log1p` giá ≈ 12.

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

| Tập | MSE | RMSE | MAE | MAPE | R² | Max_Error |
|---|---:|---:|---:|---:|---:|---:|
| Train (`1168`) | 226,747,892 | $15,058 | $9,118 | 5.18% | 0.9620 | $167,291 |
| Test (`292`) | 707,274,319 | $26,595 | $15,563 | 9.08% | 0.9078 | $219,460 |

- **RMSLE (Test) = `0.1312`**, thấp nhất trong 4 mô hình; MAPE `9.08%` cũng thấp nhất, nhưng `Max_Error` ($219,460) cao hơn Linear Regression ($119,187).
- **Hội tụ:** best epoch `69`/94; val MSE (log) `0.01753`; huấn luyện `2.8308s`, dự đoán `0.0017s` cho `292` mẫu.
- **Overfitting:** Train R² `0.9620` so với Test R² `0.9078` — còn khoảng cách đáng kể dù đã có $L_2$ + Dropout + EarlyStopping.
- **5-Fold CV:** `CV R² = 0.7518 ± 0.1719`, `CV RMSE = $36,522`, `CV RMSLE = 0.1386 ± 0.0258`. R² dao động mạnh vì hai căn ngoại lai `Id 524`, `Id 1299` (xem `Evaluation_Phase.md`); RMSLE ổn định hơn và là thấp nhất trong 4 mô hình.
- **Không gian ẩn:** PC1 của tầng ẩn cuối (32 nơ-ron) giải thích `79.8%` phương sai và tương quan `+0.945` với `log1p(giá)`; `3` nơ-ron ReLU không kích hoạt với mọi mẫu Test.
- **Tuning kiến trúc:** MLP_Small: CV R² `0.6359`, Test R² `0.9201`; MLP_Baseline: CV R² `0.7518`, Test R² `0.9078`; MLP_Wide: CV R² `0.8257`, Test R² `0.8979`; MLP_Deep: CV R² `0.8661`, Test R² `0.8727`. Thứ hạng theo CV và theo Test đảo ngược nhau nên không thể kết luận kiến trúc tối ưu.
- **Chẩn đoán phần dư (log1p):** `AIC = 95,414.0`, `BIC = 343,630.0`, `F = 68.68`, `Adj R² (log) = 0.9458`, `Durbin-Watson = 1.868`, `Jarque-Bera = 28,393`, `skew = -2.27`, `kurtosis = 26.72` (AIC/BIC chỉ để tham khảo vì `49,025` tham số ≫ `1168` mẫu).

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Số đặc trưng | Vai trò |
|---|---:|---:|---|
| Train | `1168` | `301` | Huấn luyện (MLP dùng Train_sub, Validation để dừng sớm) |
| Test | `292` | `301` | Đánh giá cuối (khóa kín tới bước đánh giá) |
