# THỐNG KÊ CHI TIẾT TOÀN BỘ MÔ HÌNH (COMPREHENSIVE MODEL SUMMARY)

Tài liệu này được trích xuất tự động 100% theo **một bố cục thống nhất kiểu `statsmodels`** từ trọng số, hệ số hồi quy, cấu trúc cây và phần dư thực tế của toàn bộ mô hình (4 mô hình chủ chốt + các biến thể kiến trúc MLP) trong lần chạy `20261202_002538_0f8dbb`. Quy ước tính toán: xem docstring đầu `src/model_summary.py` (thống kê AIC/BIC/F/DW/JB trên phần dư Train thang `log1p(SalePrice)`; MSE/RMSE/MAE/MAPE/R² thang USD; AIC/BIC của MLP và cây chỉ mang tính tham khảo vì số tham số lớn hơn số mẫu).

## 1. MLP Regression Summary
```text
Multilayer Perceptron (MLP 301-128-64-32-1) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Architecture: Input(301) -> Linear(128, ReLU) -> Linear(64, ReLU) -> Linear(32, ReLU) -> Linear(1, Linear)
Optimizer: Adam (lr=0.001, l2_lambda=0.001, dropout=0.1, batch_size=32)
Total Parameters: 49,025 | Backend: TorchMLP
==============================================================================
                            MLP(3 hidden) Results                             
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                       MLP(3 hidden)   Log Likelihood:         1221.486
Date:                     Wed, 02 Dec 2026   AIC:                   95607.028
Time:                             00:30:12   BIC:                  343822.964
Sample:                           0 - 1168   HQIC:                 189232.690
Covariance Type:             Adam Backprop   Train R² (USD):           0.9476
Test MSE / RMSE:           9.913e+08/31485   Test R² (USD):            0.8708
Test MAE / MAPE:               16534/9.28%   F-statistic:              57.782
==============================================================================
Layer (type)                   Shape     Act  Param #    W_mean    W_std  W_L2Norm
------------------------------------------------------------------------------
hidden_layer_1          (301 -> 128)    relu    38656    0.0001   0.0413    8.1163
dropout_1                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_2           (128 -> 64)    relu     8256    0.0003   0.0872    7.8961
dropout_2                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_3            (64 -> 32)    relu     2080    0.0065   0.1227    5.5584
dropout_3                  (dropout)    none        0    0.0000   0.0000    0.0000
output_layer               (32 -> 1)  linear       33    0.0390   0.1668    0.9692
------------------------------------------------------------------------------
Total Trainable Params: 49,025 | Best Epoch: 21/46 (Configured: 300)
==============================================================================
Ljung-Box (L1) (Q):                   0.41   Jarque-Bera (JB):        6130.76
Prob(Q):                              0.52   Prob(JB):                   0.00
Heteroskedasticity (H):               1.02   Skew:                      -1.34
Prob(H) (two-sided):                  0.87   Kurtosis:                  13.90
Durbin-Watson:                       1.961   Residual Variance:       0.00719
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
------------------------------------------------------------------------------
```

## 2. Linear Regression Summary
```text
Linear Regression (OLS) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Method: Ordinary Least Squares (sklearn.linear_model.LinearRegression)
Total Parameters: 302
==============================================================================
                                 OLS Results                                  
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                                 OLS   Log Likelihood:         1134.210
Date:                     Wed, 02 Dec 2026   AIC:                   -1664.420
Time:                             00:30:12   BIC:                    -135.380
Sample:                           0 - 1168   HQIC:                  -1087.675
Covariance Type:                Non-robust   Train R² (USD):           0.9494
Test MSE / RMSE:           5.245e+08/22902   Test R² (USD):            0.9316
Test MAE / MAPE:               15076/9.22%   F-statistic:              49.362
==============================================================================
Intercept (log1p price): 9.47459  |  Số hệ số: 301
Top 12 hệ số theo |coef| (đặc trưng số đã chuẩn hóa; one-hot nhị phân):
Feature                                                 Coef
------------------------------------------------------------------------------
PoolQC_None                                          1.95871
RoofMatl_ClyTile                                    -1.51868
PoolQC_Gd                                           -0.97703
Condition2_PosN                                     -0.76834
PoolQC_Fa                                           -0.69540
RoofMatl_Metal                                       0.34673
Condition2_Feedr                                     0.34474
Condition2_RRAe                                     -0.32551
Condition2_PosA                                      0.32434
Functional_Sev                                      -0.31451
GarageQual_Ex                                        0.30594
RoofMatl_Roll                                        0.28772
==============================================================================
Ljung-Box (L1) (Q):                   0.48   Jarque-Bera (JB):        6113.93
Prob(Q):                              0.49   Prob(JB):                   0.00
Heteroskedasticity (H):               0.85   Skew:                      -0.95
Prob(H) (two-sided):                  0.12   Kurtosis:                  14.05
Durbin-Watson:                       2.039   Residual Variance:       0.00840
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
[3] Cột one-hot cộng lại bằng 1 nên đa cộng tuyến hoàn hảo với intercept: hệ số chỉ có nghĩa tương đối, không dùng để suy diễn nhân quả.
------------------------------------------------------------------------------
```

## 3. Decision Tree Summary
```text
Decision Tree Regression (CART) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Method: CART (max_depth=6, min_samples_split=5, min_samples_leaf=2)
Total Parameters (nút): 117
==============================================================================
                             DecisionTree Results                             
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                        DecisionTree   Log Likelihood:          700.531
Date:                     Wed, 02 Dec 2026   AIC:                   -1167.061
Time:                             00:30:12   BIC:                    -574.685
Sample:                           0 - 1168   HQIC:                   -943.620
Covariance Type:              Greedy Split   Train R² (USD):           0.8913
Test MSE / RMSE:           2.053e+09/45306   Test R² (USD):            0.7324
Test MAE / MAPE:              27102/15.61%   F-statistic:              21.982
==============================================================================
max_depth (cấu hình/thực tế): 6/6 | Số lá: 59 | Tổng số nút: 117
Top 12 độ quan trọng đặc trưng (Gini/MSE reduction):
Feature                                           Importance
------------------------------------------------------------------------------
OverallQual                                          0.62183
GrLivArea                                            0.13270
TotalBsmtSF                                          0.08093
GarageCars                                           0.03190
BsmtFinSF1                                           0.01923
CentralAir_Y                                         0.01796
OverallCond                                          0.01544
GarageType_Detchd                                    0.01068
GarageArea                                           0.00698
BsmtUnfSF                                            0.00678
1stFlrSF                                             0.00663
LotArea                                              0.00639
==============================================================================
Ljung-Box (L1) (Q):                   0.08   Jarque-Bera (JB):         368.59
Prob(Q):                              0.78   Prob(JB):                   0.00
Heteroskedasticity (H):               0.83   Skew:                      -0.60
Prob(H) (two-sided):                  0.06   Kurtosis:                   5.48
Durbin-Watson:                       2.016   Residual Variance:       0.01766
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
------------------------------------------------------------------------------
```

## 4. Random Forest Summary
```text
Random Forest Regression (Ensemble) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Method: Random Forest (n_estimators=100, max_depth=10, max_features='sqrt')
Total Parameters (nút của cả rừng): 35,448
==============================================================================
                             RandomForest Results                             
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                        RandomForest   Log Likelihood:         1044.936
Date:                     Wed, 02 Dec 2026   AIC:                   68806.128
Time:                             00:30:12   BIC:                  248281.060
Sample:                           0 - 1168   HQIC:                 136503.068
Covariance Type:        Bagging (bootstrap)   Train R² (USD):           0.9198
Test MSE / RMSE:           1.458e+09/38179   Test R² (USD):            0.8100
Test MAE / MAPE:              20047/11.72%   F-statistic:              41.956
==============================================================================
n_estimators: 100 | max_features: sqrt (thực tế sqrt) | độ sâu TB: 10.0
Tổng số nút của cả rừng: 35,448
Top 12 độ quan trọng đặc trưng (trung bình các cây):
Feature                                           Importance
------------------------------------------------------------------------------
OverallQual                                          0.08252
GrLivArea                                            0.06686
GarageCars                                           0.04768
TotalBsmtSF                                          0.04546
GarageYrBlt                                          0.03850
YearBuilt                                            0.03846
GarageArea                                           0.03438
FullBath                                             0.03183
1stFlrSF                                             0.03063
YearRemodAdd                                         0.02873
ExterQual_TA                                         0.02771
BsmtFinSF1                                           0.02573
==============================================================================
Ljung-Box (L1) (Q):                   0.02   Jarque-Bera (JB):        2196.06
Prob(Q):                              0.88   Prob(JB):                   0.00
Heteroskedasticity (H):               0.90   Skew:                      -0.92
Prob(H) (two-sided):                  0.30   Kurtosis:                   9.46
Durbin-Watson:                       2.007   Residual Variance:       0.00979
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
------------------------------------------------------------------------------
```

## 5. MLP_Small (301->64->32->1) Summary
```text
MLP_Small (301->64->32->1) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Architecture: Input(301) -> Linear(64, ReLU) -> Linear(32, ReLU) -> Linear(1, Linear)
Optimizer: Adam (lr=0.001, l2_lambda=0.001, dropout=0.1, batch_size=32)
Total Parameters: 21,441 | Backend: TorchMLP
==============================================================================
                            MLP(2 hidden) Results                             
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                       MLP(2 hidden)   Log Likelihood:         1249.186
Date:                     Wed, 02 Dec 2026   AIC:                   40383.629
Time:                             00:30:12   BIC:                  148940.444
Sample:                           0 - 1168   HQIC:                  81330.652
Covariance Type:             Adam Backprop   Train R² (USD):           0.9522
Test MSE / RMSE:           1.013e+09/31828   Test R² (USD):            0.8679
Test MAE / MAPE:               16651/9.39%   F-statistic:              60.728
==============================================================================
Layer (type)                   Shape     Act  Param #    W_mean    W_std  W_L2Norm
------------------------------------------------------------------------------
hidden_layer_1           (301 -> 64)    relu    19328   -0.0008   0.0338    4.6949
dropout_1                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_2            (64 -> 32)    relu     2080    0.0016   0.0962    4.3519
dropout_2                  (dropout)    none        0    0.0000   0.0000    0.0000
output_layer               (32 -> 1)  linear       33   -0.0154   0.1714    0.9737
------------------------------------------------------------------------------
Total Trainable Params: 21,441 | Best Epoch: 42/67 (Configured: 300)
==============================================================================
Ljung-Box (L1) (Q):                   1.14   Jarque-Bera (JB):       16317.15
Prob(Q):                              0.29   Prob(JB):                   0.00
Heteroskedasticity (H):               0.90   Skew:                      -0.99
Prob(H) (two-sided):                  0.29   Kurtosis:                  21.20
Durbin-Watson:                       1.936   Residual Variance:       0.00690
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
------------------------------------------------------------------------------
```

## 6. MLP_Wide (301->256->128->1) Summary
```text
MLP_Wide (301->256->128->1) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Architecture: Input(301) -> Linear(256, ReLU) -> Linear(128, ReLU) -> Linear(1, Linear)
Optimizer: Adam (lr=0.001, l2_lambda=0.001, dropout=0.1, batch_size=32)
Total Parameters: 110,337 | Backend: TorchMLP
==============================================================================
                            MLP(2 hidden) Results                             
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                       MLP(2 hidden)   Log Likelihood:         1372.048
Date:                     Wed, 02 Dec 2026   AIC:                  217929.904
Time:                             00:30:13   BIC:                  776571.450
Sample:                           0 - 1168   HQIC:                 428646.367
Covariance Type:             Adam Backprop   Train R² (USD):           0.9601
Test MSE / RMSE:           8.266e+08/28751   Test R² (USD):            0.8922
Test MAE / MAPE:               16230/9.68%   F-statistic:              75.621
==============================================================================
Layer (type)                   Shape     Act  Param #    W_mean    W_std  W_L2Norm
------------------------------------------------------------------------------
hidden_layer_1          (301 -> 256)    relu    77312   -0.0001   0.0286    7.9280
dropout_1                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_2          (256 -> 128)    relu    32896   -0.0009   0.0425    7.6903
dropout_2                  (dropout)    none        0    0.0000   0.0000    0.0000
output_layer              (128 -> 1)  linear      129   -0.0155   0.1052    1.2031
------------------------------------------------------------------------------
Total Trainable Params: 110,337 | Best Epoch: 53/78 (Configured: 300)
==============================================================================
Ljung-Box (L1) (Q):                   0.61   Jarque-Bera (JB):       26830.23
Prob(Q):                              0.44   Prob(JB):                   0.00
Heteroskedasticity (H):               0.97   Skew:                      -2.27
Prob(H) (two-sided):                  0.74   Kurtosis:                  26.04
Durbin-Watson:                       1.954   Residual Variance:       0.00559
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
------------------------------------------------------------------------------
```

## 7. MLP_Deep (301->256->128->64->32->1) Summary
```text
MLP_Deep (301->256->128->64->32->1) Model Summary – House Price Prediction
==============================================================================
Data: Ames Housing Dataset (data/raw/train.csv)
Number of observations: 1460 (Train: 1168 | Test: 292)
Architecture: Input(301) -> Linear(256, ReLU) -> Linear(128, ReLU) -> Linear(64, ReLU) -> Linear(32, ReLU) -> Linear(1, Linear)
Optimizer: Adam (lr=0.001, l2_lambda=0.001, dropout=0.1, batch_size=32)
Total Parameters: 120,577 | Backend: TorchMLP
==============================================================================
                            MLP(4 hidden) Results                             
==============================================================================
Dep. Variable:            log1p(SalePrice)   No. Observations:           1168
Model:                       MLP(4 hidden)   Log Likelihood:         1256.303
Date:                     Wed, 02 Dec 2026   AIC:                  238641.395
Time:                             00:30:13   BIC:                  849128.553
Sample:                           0 - 1168   HQIC:                 468913.733
Covariance Type:             Adam Backprop   Train R² (USD):           0.9403
Test MSE / RMSE:           9.447e+08/30736   Test R² (USD):            0.8768
Test MAE / MAPE:               16783/9.61%   F-statistic:              61.508
==============================================================================
Layer (type)                   Shape     Act  Param #    W_mean    W_std  W_L2Norm
------------------------------------------------------------------------------
hidden_layer_1          (301 -> 256)    relu    77312    0.0002   0.0312    8.6722
dropout_1                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_2          (256 -> 128)    relu    32896    0.0005   0.0487    8.8166
dropout_2                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_3           (128 -> 64)    relu     8256    0.0007   0.0747    6.7587
dropout_3                  (dropout)    none        0    0.0000   0.0000    0.0000
hidden_layer_4            (64 -> 32)    relu     2080    0.0040   0.1109    5.0211
dropout_4                  (dropout)    none        0    0.0000   0.0000    0.0000
output_layer               (32 -> 1)  linear       33   -0.0394   0.2423    1.3885
------------------------------------------------------------------------------
Total Trainable Params: 120,577 | Best Epoch: 36/61 (Configured: 300)
==============================================================================
Ljung-Box (L1) (Q):                   1.57   Jarque-Bera (JB):       11525.25
Prob(Q):                              0.21   Prob(JB):                   0.00
Heteroskedasticity (H):               0.99   Skew:                      -1.34
Prob(H) (two-sided):                  0.94   Kurtosis:                  18.15
Durbin-Watson:                       2.071   Residual Variance:       0.00681
==============================================================================

Notes:
[1] Tham số và chỉ số được trích xuất động từ mô hình thực nghiệm (không nhập tay).
[2] AIC/BIC/F/DW/JB tính trên phần dư Train ở thang log1p(SalePrice); Train/Test MSE, RMSE, MAE, MAPE, R² ở thang USD.
------------------------------------------------------------------------------
```

## 8. K-Fold Cross-Validation & Architecture Comparison Summary
```text
K-Fold Cross-Validation & MLP Architecture Tuning Summary
==============================================================================
1. 5-FOLD CROSS-VALIDATION RESULTS (1168 mẫu Train, imputer/scaler/encoder fit riêng từng fold)
------------------------------------------------------------------------------
            Model  K_Folds  CV_MSE_Mean   CV_MSE_Std  CV_RMSE_Mean  CV_MAE_Mean  CV_MAPE_Mean  CV_R2_Mean  CV_R2_Std  CV_Max_Error_Mean  CV_Max_Error_Max  CV_Train_Time_Mean_Sec  CV_Train_Time_Total_Sec  CV_RMSLE_Mean  CV_RMSLE_Std
   MLP Regression        5 1.020780e+09 5.644757e+08    30874.4448   16626.7743        9.4420      0.8335     0.0787        268570.2625       497647.6875                  8.5110                  42.5550         0.1351        0.0164
    Random Forest        5 1.170174e+09 2.164732e+08    34067.8321   19211.7386       10.6115      0.8049     0.0203        256401.0963       382303.9820                  0.2136                   1.0681         0.1539        0.0148
    Decision Tree        5 1.826092e+09 4.866188e+08    42370.6774   26552.3148       15.1113      0.6977     0.0537        284178.1177       503760.9748                  0.0200                   0.1000         0.2032        0.0206
Linear Regression        5 4.174521e+09 5.586885e+09    53026.1530   18491.6129       10.8951      0.3514     0.8194        660411.9846      1853668.6712                  0.0789                   0.3945         0.1659        0.0254
==============================================================================
2. MLP ARCHITECTURE & HYPERPARAMETER TUNING COMPARISON
------------------------------------------------------------------------------
                       Architecture       Hidden_Units  Total_Params    Train_MSE      Val_MSE     Test_MSE  Test_RMSE   Test_MAE  Test_MAPE  Test_R2  Test_RMSLE  CV_R2_Mean  CV_RMSLE_Mean
         MLP_Small (301->64->32->1)           [64, 32]         21441 1.356775e+08 8.816814e+08 1.013007e+09 31827.7703 16650.6795     9.3877   0.8679      0.1390      0.6964         0.1378
 MLP_Baseline (301->128->64->32->1)      [128, 64, 32]         49025 2.064167e+08 7.364233e+08 9.912941e+08 31484.8239 16534.4148     9.2781   0.8708      0.1365      0.8335         0.1351
        MLP_Wide (301->256->128->1)         [256, 128]        110337 1.133882e+08 7.347607e+08 8.266452e+08 28751.4388 16229.8300     9.6787   0.8922      0.1430      0.7798         0.1439
MLP_Deep (301->256->128->64->32->1) [256, 128, 64, 32]        120577 2.552668e+08 7.591577e+08 9.447051e+08 30736.0546 16782.9236     9.6132   0.8768      0.1372      0.8127         0.1323
==============================================================================
Ghi chú: Train_MSE/Val_MSE/Test_* của bảng tuning chỉ để báo cáo; so sánh kiến trúc dựa trên CV_R2_Mean / CV_RMSLE_Mean (không chọn theo Test).
```
