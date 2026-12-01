"""Định nghĩa mô hình (`src/model.py`): MLP Regression (2 backend: PyTorch / NumPy) + 3 mô hình đối chiếu.

Cả hai backend có CÙNG giao diện: fit(X_tr, y_tr, X_val, y_val) / predict(X) / save(path) / load(path).
- "torch" : giống phiên bản PyTorch của Lab04 (nn.Sequential, Adam, weight_decay = L2).
- "numpy" : tự cài Forward/Backprop/Adam/L2/Dropout từ đầu (NumPySequentialMLP) — minh họa lý thuyết Chương 5
            và chạy được khi máy không cài PyTorch.
"""
import copy
import subprocess
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


def torch_available() -> bool:
    """
    What: Kiểm tra PyTorch có import được an toàn không.
    Why: Một số môi trường làm crash cả tiến trình khi import torch (không bắt được bằng try/except), nên thử trong tiến trình con.
    Input: Không.
    Output: bool.
    How: subprocess chạy `import torch`, returncode == 0 là dùng được.
    """
    try:
        return subprocess.run([sys.executable, "-c", "import torch"], capture_output=True, timeout=120).returncode == 0
    except Exception:
        return False


_BACKEND_CACHE: Dict[str, str] = {}


def resolve_backend(config: Dict[str, Any]) -> str:
    """
    What: Chọn backend MLP theo config.mlp_model.backend ("auto" | "torch" | "numpy").
    Why: Chạy được trên mọi máy; "auto" ưu tiên PyTorch nếu có.
    Input: config.
    Output: "torch" hoặc "numpy".
    How: auto -> torch_available() (có cache).
    """
    want = config["mlp_model"].get("backend", "auto")
    if want != "auto":
        return want
    if "auto" not in _BACKEND_CACHE:
        _BACKEND_CACHE["auto"] = "torch" if torch_available() else "numpy"
    return _BACKEND_CACHE["auto"]


def get_backend_info(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    What: Trả thông tin backend để ghi vào log/metadata/báo cáo.
    Why: Minh bạch môi trường thực nghiệm (Quy tắc 5).
    Input: config.
    Output: Dict.
    How: resolve_backend + phiên bản thư viện.
    """
    import sklearn
    b = resolve_backend(config)
    return {"mlp_backend": "PyTorch (torch.nn.Module)" if b == "torch" else "NumPy (NumpyMLP — tự cài Backprop/Adam)",
            "backend_key": b, "has_pytorch": bool(b == "torch" or torch_available()), "numpy": np.__version__,
            "baseline_backend": f"scikit-learn {sklearn.__version__}", "device": "cpu"}


class _BaseMLP:
    """Phần dùng chung: siêu tham số từ config, lịch sử huấn luyện, EarlyStopping."""

    def __init__(self, n_features: int, hidden_units: List[int], config: Dict[str, Any]):
        m = config["mlp_model"]
        self.n_features, self.hidden_units = n_features, list(hidden_units)
        self.lr, self.wd, self.dropout = m["learning_rate"], m["l2_lambda"], m["dropout_rate"]
        self.beta1, self.beta2, self.eps = m.get("beta_1", 0.9), m.get("beta_2", 0.999), m.get("epsilon", 1e-8)
        self.batch_size, self.epochs, self.es = m["batch_size"], m["epochs"], m["early_stopping"]
        self.seed = config["data"]["random_state"]
        self.history: List[Dict[str, float]] = []
        self.best_epoch, self.best_val = 0, float("inf")
        self.y_mean = 0.0   # căn giữa mục tiêu: học phần dư quanh trung bình Train_sub, cộng lại khi dự đoán

    def layer_names(self) -> List[str]:
        """
        What: Trả về tên các tầng (hidden_layer_1..N, output_layer).
        Why: Đặt tên tầng nhất quán trong Model Summary và metadata.
        Input: Không (dùng self.hidden_units).
        Output: List[str].
        How: Đánh số theo thứ tự tầng ẩn rồi thêm output_layer.
        """
        return [f"hidden_layer_{i + 1}" for i in range(len(self.hidden_units))] + ["output_layer"]

    def layer_table(self) -> List[Dict[str, Any]]:
        """
        What: Bảng từng tầng (type, shape, activation, số tham số, thống kê trọng số).
        Why: Phục vụ Model Summary kiểu statsmodels.
        Input: Không.
        Output: List[dict] gồm cả tầng Dropout.
        How: Duyệt các ma trận trọng số (in, out) của mô hình.
        """
        rows, names = [], self.layer_names()
        for i, (W, b) in enumerate(self.weights()):
            last = i == len(names) - 1
            rows.append({"name": names[i], "shape": f"({W.shape[0]} -> {W.shape[1]})", "act": "linear" if last else "relu",
                         "params": int(W.size + b.size), "w_mean": float(W.mean()), "w_std": float(W.std()),
                         "w_l2": float(np.linalg.norm(W))})
            if not last and self.dropout > 0:
                rows.append({"name": f"dropout_{i + 1}", "shape": "(dropout)", "act": "none", "params": 0,
                             "w_mean": 0.0, "w_std": 0.0, "w_l2": 0.0})
        return rows


class NumpyMLP(_BaseMLP):
    """
    What: MLP viết thuần NumPy: ReLU, Dropout (inverted), MSE, Adam, L2.
    Why: Làm rõ Forward/Backpropagation theo Chương 5 và loại bỏ phụ thuộc PyTorch.
    Input: n_features, hidden_units, config.
    Output: Đối tượng có fit/predict/save/load.
    How: He initialization; L2 cộng vào gradient (giống Adam weight_decay của PyTorch).
    """

    def __init__(self, n_features, hidden_units, config):
        super().__init__(n_features, hidden_units, config)
        rng = np.random.default_rng(self.seed)
        sizes = [n_features] + self.hidden_units + [1]
        self.W = [rng.normal(0, np.sqrt(2.0 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    @property
    def n_parameters(self) -> int:
        """
        What: Tổng số tham số huấn luyện (trọng số + bias) của NumpyMLP.
        Why: Báo cáo độ phức tạp và dùng cho AIC/BIC.
        Input: Không.
        Output: int.
        How: Cộng size của mọi ma trận W và vector b.
        """
        return int(sum(w.size + b.size for w, b in zip(self.W, self.b)))

    def weights(self):
        """
        What: Trả về danh sách (W, b) từng tầng, W có dạng (in, out).
        Why: Giao diện chung với TorchMLP cho layer_table và phân tích không gian ẩn.
        Input: Không.
        Output: List[(ndarray, ndarray)].
        How: zip(self.W, self.b).
        """
        return list(zip(self.W, self.b))

    def _forward(self, X, train: bool, rng=None):
        """
        What: Lan truyền thuận qua mọi tầng, trả về kích hoạt từng tầng và mặt nạ Dropout.
        Why: Dùng chung cho predict (train=False) và fit (train=True, cần để backprop).
        Input: X (ndarray), train (bool), rng (Generator, cần khi train).
        Output: (acts, masks).
        How: ReLU cho tầng ẩn (+ inverted Dropout khi train), tầng ra tuyến tính.
        """
        acts, masks, a = [X], [], X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if i < len(self.W) - 1:                      # tầng ẩn: ReLU (+ Dropout khi train)
                a = np.maximum(z, 0)
                mask = None
                if train and self.dropout > 0:
                    mask = (rng.random(a.shape) >= self.dropout) / (1 - self.dropout)
                    a = a * mask
                masks.append(mask)
            else:
                a = z                                      # tầng ra: Linear
            acts.append(a)
        return acts, masks

    def predict(self, X) -> np.ndarray:
        """
        What: Dự đoán (không Dropout).
        Why: Suy luận ổn định.
        Input: X (ndarray).
        Output: ndarray 1 chiều (thang mô hình).
        How: _forward(train=False) rồi cộng y_mean.
        """
        return self._forward(np.asarray(X, float), False)[0][-1].ravel() + self.y_mean

    def fit(self, X, y, Xv, yv, epochs: Optional[int] = None, verbose: bool = False):
        """
        What: Huấn luyện mini-batch Adam + EarlyStopping trên Validation.
        Why: Giảm Overfitting; khôi phục trọng số tốt nhất.
        Input: X, y, Xv, yv; epochs tùy chọn.
        Output: self (history: epoch, loss, mae, val_loss, val_mae).
        How: Backprop: dL/dz_out = 2(ŷ-y)/n; ngược qua ReLU*mask; Adam + wd*W (L2).
        """
        X, y, Xv, yv = (np.asarray(v, float) for v in (X, y, Xv, yv))
        self.y_mean = float(y.mean())          # chỉ tính trên Train_sub (không rò rỉ)
        rng = np.random.default_rng(self.seed)
        params = self.W + self.b
        mom = [np.zeros_like(p) for p in params]; var = [np.zeros_like(p) for p in params]
        t, wait, best = 0, 0, None
        for epoch in range(1, (epochs or self.epochs) + 1):
            perm, run, run_abs = rng.permutation(len(X)), 0.0, 0.0
            for i in range(0, len(X), self.batch_size):
                idx = perm[i:i + self.batch_size]
                xb, yb = X[idx], (y[idx] - self.y_mean)[:, None]
                acts, masks = self._forward(xb, True, rng)
                err = acts[-1] - yb
                run += float((err ** 2).sum()); run_abs += float(np.abs(err).sum())
                delta, gW, gb = 2 * err / len(idx), [None] * len(self.W), [None] * len(self.b)
                for l in range(len(self.W) - 1, -1, -1):
                    gW[l], gb[l] = acts[l].T @ delta, delta.sum(0)
                    if l > 0:
                        delta = (delta @ self.W[l].T) * (acts[l] > 0)
                        if masks[l - 1] is not None:
                            delta = delta * masks[l - 1]
                grads = [g + self.wd * p for g, p in zip(gW, self.W)] + gb
                t += 1
                for k, (p, g) in enumerate(zip(params, grads)):
                    mom[k] = self.beta1 * mom[k] + (1 - self.beta1) * g
                    var[k] = self.beta2 * var[k] + (1 - self.beta2) * g * g
                    p -= self.lr * (mom[k] / (1 - self.beta1 ** t)) / (np.sqrt(var[k] / (1 - self.beta2 ** t)) + self.eps)
            pv = self.predict(Xv)
            val, val_mae = float(np.mean((pv - yv) ** 2)), float(np.mean(np.abs(pv - yv)))
            self.history.append({"epoch": epoch, "loss": run / len(X), "mae": run_abs / len(X), "val_loss": val, "val_mae": val_mae})
            if val < self.best_val - self.es["min_delta"]:
                self.best_val, self.best_epoch, wait = val, epoch, 0
                best = (copy.deepcopy(self.W), copy.deepcopy(self.b))
            else:
                wait += 1
                if self.es["enabled"] and wait >= self.es["patience"]:
                    if verbose:
                        print(f"[TRAIN] EarlyStopping tại epoch {epoch} (best={self.best_epoch})")
                    break
        if self.es["restore_best_weights"] and best is not None:
            self.W, self.b = best
        return self

    def save(self, path) -> None:
        """What: Lưu trọng số .npz. Why: Evaluate nạp lại. Input: path. Output: None. How: np.savez."""
        np.savez(path, hidden=np.array(self.hidden_units), n_features=self.n_features, y_mean=self.y_mean,
                 **{f"W{i}": w for i, w in enumerate(self.W)}, **{f"b{i}": b for i, b in enumerate(self.b)})

    @classmethod
    def load(cls, path, config):
        """What: Nạp mô hình từ .npz. Why: Đánh giá/suy luận không cần huấn luyện lại. Input: path, config. Output: NumpyMLP. How: dựng lại kiến trúc rồi gán W,b."""
        d = np.load(path)
        m = cls(int(d["n_features"]), d["hidden"].tolist(), config)
        m.W = [d[f"W{i}"] for i in range(len(m.W))]; m.b = [d[f"b{i}"] for i in range(len(m.b))]
        m.y_mean = float(d["y_mean"])
        return m


class TorchMLP(_BaseMLP):
    """
    What: MLP PyTorch (nn.Sequential) cùng giao diện với NumpyMLP.
    Why: Dùng khi máy có PyTorch (nhanh hơn, có GPU).
    Input: n_features, hidden_units, config.
    Output: Đối tượng có fit/predict/save/load.
    How: Linear-ReLU-Dropout xếp tầng; Adam(weight_decay = l2_lambda) = điều chuẩn L2.
    Lưu ý: nhánh này chưa được kiểm chứng trong môi trường tạo bài (không cài được PyTorch).
    """

    def __init__(self, n_features, hidden_units, config):
        import torch
        from torch import nn
        super().__init__(n_features, hidden_units, config)
        torch.manual_seed(self.seed)
        layers, prev = [], n_features
        for u in self.hidden_units:
            layers += [nn.Linear(prev, u), nn.ReLU(), nn.Dropout(self.dropout)]; prev = u
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        for mod in self.net:
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu"); nn.init.zeros_(mod.bias)

    @property
    def n_parameters(self) -> int:
        """
        What: Tổng số tham số huấn luyện của TorchMLP.
        Why: Báo cáo độ phức tạp và dùng cho AIC/BIC.
        Input: Không.
        Output: int.
        How: Cộng numel của tham số requires_grad.
        """
        return int(sum(p.numel() for p in self.net.parameters() if p.requires_grad))

    def weights(self):
        """
        What: Trả về danh sách (W, b) từng tầng Linear, W có dạng (in, out).
        Why: Giao diện chung với NumpyMLP cho layer_table và phân tích không gian ẩn.
        Input: Không.
        Output: List[(ndarray, ndarray)].
        How: Lấy weight.T và bias của các nn.Linear.
        """
        import torch
        return [(m.weight.detach().numpy().T, m.bias.detach().numpy()) for m in self.net if isinstance(m, torch.nn.Linear)]

    def predict(self, X) -> np.ndarray:
        """What: Dự đoán eval-mode. Why: Tắt Dropout. Input: X. Output: ndarray. How: no_grad."""
        import torch
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy().ravel() + self.y_mean

    def fit(self, X, y, Xv, yv, epochs: Optional[int] = None, verbose: bool = False):
        """What: Huấn luyện Adam+MSE+EarlyStopping. Why: như NumpyMLP. Input: X,y,Xv,yv. Output: self. How: vòng lặp mini-batch chuẩn PyTorch."""
        import torch
        from torch import nn
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd, betas=(self.beta1, self.beta2), eps=self.eps)
        lf = nn.MSELoss()
        self.y_mean = float(np.mean(y))
        Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
        yt = torch.tensor(np.asarray(y) - self.y_mean, dtype=torch.float32).view(-1, 1)
        gen = torch.Generator().manual_seed(self.seed)
        wait, best_state = 0, None
        for epoch in range(1, (epochs or self.epochs) + 1):
            self.net.train(); perm = torch.randperm(len(Xt), generator=gen); run = run_abs = 0.0
            for i in range(0, len(Xt), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad(); out = self.net(Xt[idx]); loss = lf(out, yt[idx]); loss.backward(); opt.step()
                run += loss.item() * len(idx); run_abs += (out - yt[idx]).abs().sum().item()
            pv = self.predict(Xv); val = float(np.mean((pv - np.asarray(yv)) ** 2)); val_mae = float(np.mean(np.abs(pv - np.asarray(yv))))
            self.history.append({"epoch": epoch, "loss": run / len(Xt), "mae": run_abs / len(Xt), "val_loss": val, "val_mae": val_mae})
            if val < self.best_val - self.es["min_delta"]:
                self.best_val, self.best_epoch, wait = val, epoch, 0
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                wait += 1
                if self.es["enabled"] and wait >= self.es["patience"]:
                    break
        if self.es["restore_best_weights"] and best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def save(self, path) -> None:
        """What: Lưu state_dict. Why: Nạp lại khi đánh giá. Input: path. Output: None. How: torch.save."""
        import torch
        torch.save({"state": self.net.state_dict(), "n_features": self.n_features, "hidden": self.hidden_units, "y_mean": self.y_mean}, path)

    @classmethod
    def load(cls, path, config):
        """What: Nạp mô hình. Why: Đánh giá. Input: path, config. Output: TorchMLP. How: dựng kiến trúc rồi load_state_dict."""
        import torch
        ck = torch.load(path, weights_only=False)
        m = cls(ck["n_features"], ck["hidden"], config); m.net.load_state_dict(ck["state"]); m.y_mean = ck["y_mean"]; return m


def build_mlp(n_features: int, config: Dict[str, Any], hidden_units: Optional[List[int]] = None):
    """
    What: Tạo MLP theo backend đã chọn.
    Why: Dùng chung cho train, CV, tuning.
    Input: n_features, config, hidden_units tùy chọn.
    Output: NumpyMLP hoặc TorchMLP.
    How: resolve_backend -> lớp tương ứng.
    """
    units = hidden_units or [l["units"] for l in config["mlp_model"]["hidden_layers"]]
    return (TorchMLP if resolve_backend(config) == "torch" else NumpyMLP)(n_features, units, config)


def mlp_file_name(config: Dict[str, Any]) -> str:
    """What: Tên tệp lưu MLP theo backend. Why: .pt vs .npz. Input: config. Output: str. How: resolve_backend."""
    return "models/mlp_regression.pt" if resolve_backend(config) == "torch" else "models/mlp_regression.npz"


def load_mlp(config: Dict[str, Any]):
    """What: Nạp MLP đã lưu. Why: Evaluate/Inference. Input: config. Output: MLP. How: chọn lớp theo backend."""
    from src.utils import resolve
    return (TorchMLP if resolve_backend(config) == "torch" else NumpyMLP).load(resolve(mlp_file_name(config)), config)


def build_baselines(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    What: Tạo Linear Regression, Decision Tree, Random Forest từ config.
    Why: Đối sánh công bằng với MLP trên cùng Train/Test (Task 6 của đề bài).
    Input: config.
    Output: Dict tên -> estimator chưa fit.
    How: Khởi tạo theo baseline_models; Random Forest dùng max_features="sqrt" (= int(sqrt(n_features))).
    """
    b = config["baseline_models"]
    return {"Linear Regression": LinearRegression(**b["linear_regression"]),
            "Decision Tree": DecisionTreeRegressor(**b["decision_tree"]),
            "Random Forest": RandomForestRegressor(**b["random_forest"], n_jobs=-1)}
