# Training Phase — Huấn luyện MLP & 3 Mô hình Đối chiếu (`docs/Training_Phase.md`)

## 1. Purpose — Mục đích

Giai đoạn huấn luyện (`src/model.py`, `src/train.py`) xây dựng **MLP Regression** `301 → 128 → 64 → 32 → 1` và huấn luyện song song `Linear Regression`, `Decision Tree`, `Random Forest` trên cùng dữ liệu. MLP sử dụng điều chuẩn **$L_2$**, **Dropout** và **EarlyStopping** để kiểm soát overfitting; tập `Test` **không** tham gia (`AC05`).

## 2. Input — Output

### Input

| Input | Description |
|---|---|
| `X_train_sub` `(934, 301)`, `y_train_sub` | Dữ liệu cập nhật trọng số MLP (mini-batch `32`, xáo trộn mỗi epoch) |
| `X_val_scaled` `(234, 301)`, `y_val` | Giám sát `val_loss` cho `EarlyStopping` |
| `X_train_scaled` `(1168, 301)` | Huấn luyện 3 baseline (không cần Validation) |
| `config.yaml -> mlp_model` | `hidden_layers: [128, 64, 32]`, `learning_rate: 0.001`, `l2_lambda: 0.001`, `dropout_rate: 0.1`, `epochs: 300`, `batch_size: 32`, `patience: 25` |

### Output

| Output | Description |
|---|---|
| `models/mlp_regression.npz` (hoặc `.pt` với PyTorch) | Trọng số tốt nhất (epoch `69`) kèm `y_mean` dùng để căn giữa mục tiêu |
| `models/mlp_training_history.csv` & `.json` | `loss`, `mae`, `val_loss`, `val_mae` qua `94` epoch |
| `models/linear_regression.pkl`, `decision_tree.pkl`, `random_forest.pkl` | 3 mô hình đối chiếu |
| `models/training_metadata.json` | Run ID, backend, kích thước dữ liệu, kiến trúc, thời gian huấn luyện |
| `reports/figures/{mlp_training_loss_curve, mlp_train_vs_val_loss, train_val_test_split, training_time_comparison}.png` | 4 biểu đồ huấn luyện |

### Cấu trúc từng tầng (trích từ mô hình đã huấn luyện)

| Layer | Shape | Act | Param # | W_mean | W_std | W_L2Norm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| hidden_layer_1 | (301 -> 128) | relu | 38,656 | -0.0005 | 0.0183 | 3.5947 |
| dropout_1 | (dropout) | none | 0 | 0.0000 | 0.0000 | 0.0000 |
| hidden_layer_2 | (128 -> 64) | relu | 8,256 | 0.0016 | 0.0369 | 3.3413 |
| dropout_2 | (dropout) | none | 0 | 0.0000 | 0.0000 | 0.0000 |
| hidden_layer_3 | (64 -> 32) | relu | 2,080 | 0.0076 | 0.0618 | 2.8158 |
| dropout_3 | (dropout) | none | 0 | 0.0000 | 0.0000 | 0.0000 |
| output_layer | (32 -> 1) | linear | 33 | -0.0197 | 0.1852 | 1.0536 |

## 3. How to do — Quy trình thực hiện & Cơ sở toán học

```text
  Train_sub (934, 301) + Val (234, 301)   [preprocessor fit trên 1168 Train]
                          |
                          v
  y <- log1p(SalePrice) ; y_tilde = y - mean(y_train_sub)        (căn giữa mục tiêu)
                          |
                          v
  Forward: Linear(301,128)->ReLU->Dropout(0.1) ->Linear(128,64)->ReLU->Dropout ->Linear(64,32)->ReLU->Dropout ->Linear(32,1)
                          |
                          v
  Loss = MSE + L2 (l2_lambda=0.001) ; Backprop ; Adam(lr=0.001)
                          |
                          v
  Mỗi epoch: dự đoán Val (Dropout tắt) -> EarlyStopping (patience=25, min_delta=0.0001)
                          |
                          v
  Khôi phục trọng số tốt nhất (epoch 69) -> lưu models/
```

1. **Forward:** $\mathbf{a}^{(l)} = \text{ReLU}(\mathbf{a}^{(l-1)}\mathbf{W}^{(l)} + \mathbf{b}^{(l)})$, tầng ra tuyến tính.
2. **Mất mát có điều chuẩn:** $\mathcal{L} = \frac{1}{N}\sum(y-\hat y)^2 + \lambda\sum\|\mathbf{W}\|^2$ ($\lambda = 0.001$); gradient $L_2$ được cộng thẳng vào gradient MSE (giống `weight_decay` của Adam trong PyTorch).
3. **Backprop:** $\partial\mathcal{L}/\partial z_{out} = 2(\hat y - y)/N$, lan ngược qua ReLU và mặt nạ Dropout (inverted dropout).
4. **Adam:** $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 1e-08$, hiệu chỉnh độ chệch moment.
5. **Khởi tạo He:** $W \sim \mathcal{N}(0, 2/n_{in})$ phù hợp với ReLU.

## 4. Evaluation metrics — Kết quả Huấn luyện (Run `20261129_115432_0837b3`)

- **Backend:** NumPy (NumpyMLP — tự cài Backprop/Adam).
- **Hội tụ:** dừng ở epoch `94`/300, **best epoch = `69`**, best val MSE (thang log) = `0.01753`.
- **Epoch cuối:** `train_loss = 0.00609` (Dropout bật), `val_loss = 0.02009`; khoảng cách train–val còn lại cho thấy mạng vẫn overfit nhẹ dù đã có $L_2$ + Dropout.
- **Số tham số:** `49,025` (nhiều hơn `934` mẫu Train_sub) nên `EarlyStopping` là cơ chế chính để dừng đúng lúc.
- **Thời gian huấn luyện (giây):** MLP Regression: `2.8308`, Linear Regression: `0.0238`, Decision Tree: `0.0134`, Random Forest: `0.1735`.

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Số đặc trưng |
|---|---:|---:|
| `X_train_sub` | `934` | `301` |
| `X_val_scaled` | `234` | `301` |
| `X_train_scaled` (baseline) | `1168` | `301` |
