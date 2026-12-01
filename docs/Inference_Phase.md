# Inference Phase — Suy luận Giá nhà từ Dữ liệu Thô (`docs/Inference_Phase.md`)

## 1. Purpose — Mục đích

Giai đoạn suy luận (`src.evaluate.predict_house_price`, Cell "Inference" trong `notebooks/lab04.ipynb`) cho phép dự đoán giá bán một hoặc nhiều căn nhà **từ dữ liệu thô** (chưa chuẩn hóa, chưa one-hot) bằng đúng bộ biến đổi đã fit trên Train và mô hình MLP đã huấn luyện, rồi đưa kết quả về **USD**.

## 2. Input — Output

### Input

| Thành phần | Mô tả |
|---|---|
| `raw_rows` (DataFrame) | Các cột đặc trưng gốc của Ames (cột thừa như `Id`, `SalePrice` được bỏ qua; thiếu cột bắt buộc sẽ báo lỗi) |
| `models/preprocessor.pkl` | `ColumnTransformer` đã fit trên `1168` mẫu Train |
| `models/mlp_regression.npz` | Trọng số MLP tốt nhất (epoch `69`) |

### Output

| Thành phần | Mô tả |
|---|---|
| `ndarray` | Giá dự đoán (USD) = `expm1(MLP(transform(x)))` |

## 3. How to do — Quy trình thực hiện

```python
from src.evaluate import predict_house_price
price_usd = predict_house_price(raw_dataframe)     # nhiều căn cùng lúc
```

```text
raw (79 cột) -> preprocessor.transform (median / "None" / StandardScaler / OneHot, nhãn lạ -> 0)
             -> MLP.predict (Dropout tắt, cộng y_mean) -> expm1 -> USD
```

## 4. Evaluation metrics — Kết quả (Run `20261129_115432_0837b3`)

5 căn đầu tiên của tập Test:

| Id | GrLivArea | OverallQual | Neighborhood | Giá thực tế | MLP dự đoán | Sai số % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 893 | 1,068 | 6 | Sawyer | 154,500 | 144,333 | 6.5806 |
| 1,106 | 2,622 | 8 | NoRidge | 325,000 | 325,321 | 0.0987 |
| 414 | 1,028 | 5 | OldTown | 115,000 | 98,302 | 14.5197 |
| 523 | 1,664 | 6 | BrkSide | 159,000 | 161,584 | 1.6249 |
| 1,037 | 1,620 | 9 | Timber | 315,500 | 335,440 | 6.3201 |

- **Độ trễ:** lần gọi đầu (gồm nạp bộ biến đổi và 4 mô hình từ đĩa) `32.2 ms` cho 5 căn; mỗi dự đoán một căn khi mô hình đã nạp sẵn (transform + predict) trung bình `9.39 ms` (đo trên 200 lần, CPU, backend NumPy).
- Chất lượng tổng thể của suy luận chính là chỉ số Test ở `Evaluation_Phase.md` (MAPE `9.08%`, RMSE `$26,595`).

**Lưu ý khi dùng:** nhãn phân loại chưa từng thấy được mã hóa thành vector 0 (không lỗi nhưng mất thông tin); giá trị thiếu ở cột số được thay bằng median của Train; mô hình không đáng tin khi ngoại suy (ví dụ nhà > 4000 ft² — xem phân tích ngoại lai ở `Evaluation_Phase.md`).

## 5. Used data — Dữ liệu sử dụng

| Tập dữ liệu | Số mẫu | Ghi chú |
|---|---:|---|
| 5 căn đầu của Test | 5 | Chỉ minh họa; chưa tham gia huấn luyện hay chọn mô hình |
