"""Huấn luyện (`src/train.py`): MLP với EarlyStopping + 3 mô hình đối chiếu (Linear, Decision Tree, Random Forest)."""
import time
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from src.data_loader import load_housing_dataframe
from src.model import build_baselines, build_mlp, get_backend_info, mlp_file_name, resolve_backend
from src.preprocess import prepare_splits
from src.utils import ensure_dir, load_config, now_iso, resolve, save_csv, save_json, set_global_seeds

MODEL_FILES = {"Linear Regression": "models/linear_regression.pkl", "Decision Tree": "models/decision_tree.pkl",
               "Random Forest": "models/random_forest.pkl"}


def train_mlp(X_tr, y_tr, X_val, y_val, config: Dict[str, Any], hidden_units: Optional[List[int]] = None,
              epochs: Optional[int] = None, verbose: bool = False):
    """
    What: Huấn luyện MLP (Adam + MSE + L2 + Dropout) và giám sát Validation với EarlyStopping.
    Why: Tránh Overfitting; tuyệt đối không dùng tập Test ở đây (AC05).
    Input: X_tr, y_tr, X_val, y_val (ndarray); config; hidden_units, epochs tùy chọn.
    Output: (model, history DataFrame, best_epoch, best_val_mse).
    How: build_mlp (torch hoặc numpy) -> model.fit.
    """
    model = build_mlp(X_tr.shape[1], config, hidden_units)
    model.fit(X_tr, y_tr, X_val, y_val, epochs=epochs, verbose=verbose)
    return model, pd.DataFrame(model.history), model.best_epoch, model.best_val


def architecture_description(model, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    What: Mô tả kiến trúc MLP đã huấn luyện (các tầng, optimizer, điều chuẩn).
    Why: Ghi vào training_metadata.json cho báo cáo/Model Summary.
    Input: model, config.
    Output: Dict.
    How: Ghép tầng Input + hidden + output với siêu tham số từ config.
    """
    m = config["mlp_model"]
    layers = [{"name": "input_layer", "units": model.n_features, "activation": "none"}]
    layers += [{"name": n, "units": u, "activation": "relu"} for n, u in zip(model.layer_names(), model.hidden_units)]
    layers.append({"name": "output_layer", "units": 1, "activation": "linear"})
    return {"architecture_name": m["architecture_name"], "layers": layers, "optimizer": m["optimizer"],
            "learning_rate": m["learning_rate"], "l2_lambda": m["l2_lambda"], "dropout_rate": m["dropout_rate"],
            "batch_size": m["batch_size"], "loss": m["loss"], "n_parameters": model.n_parameters}


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Bước huấn luyện của pipeline: MLP + 3 baseline trên Train.
    Why: Tạo mô hình đã huấn luyện cho evaluate.py.
    Input: run_id.
    Output: Dict metadata huấn luyện.
    How: prepare_splits -> train_mlp (Train_sub/Val) -> fit baseline trên toàn bộ Train -> lưu models/ + 4 biểu đồ huấn luyện.
    """
    from src import visualize
    cfg = load_config()
    backend = get_backend_info(cfg)
    seed_info = set_global_seeds(cfg["data"]["random_state"], backend["backend_key"] == "torch")
    df, _ = load_housing_dataframe(cfg)
    s = prepare_splits(df, cfg)
    ensure_dir(resolve("models"))
    import joblib as _j
    _j.dump(s["preprocessor"], resolve("models/preprocessor.pkl"))

    t0 = time.perf_counter()
    model, hist, best_epoch, best_val = train_mlp(s["X_train_sub"], s["y_train_sub"], s["X_val_scaled"], s["y_val"], cfg, verbose=True)
    times = {"MLP Regression": round(time.perf_counter() - t0, 4)}
    model.save(resolve(mlp_file_name(cfg)))
    save_csv(hist, resolve("models/mlp_training_history.csv"))
    save_json(hist.to_dict(orient="list"), resolve("models/mlp_training_history.json"))

    for name, est in build_baselines(cfg).items():
        t0 = time.perf_counter()
        est.fit(s["X_train_scaled"], s["y_train"])
        times[name] = round(time.perf_counter() - t0, 4)
        joblib.dump(est, resolve(MODEL_FILES[name]))

    meta = {"run_id": run_id, "timestamp": now_iso(), "backend_info": backend, "seed_info": seed_info,
            "data_shapes": {"X_train_scaled": list(s["X_train_scaled"].shape), "X_train_sub": list(s["X_train_sub"].shape),
                            "X_val_scaled": list(s["X_val_scaled"].shape), "X_test_scaled": list(s["X_test_scaled"].shape)},
            "preprocess": s["info"], "mlp_architecture": architecture_description(model, cfg),
            "training": {"epochs_configured": cfg["mlp_model"]["epochs"], "epochs_run": int(len(hist)), "best_epoch": int(best_epoch),
                         "best_val_mse_log": float(best_val), "final_train_loss": float(hist["loss"].iloc[-1]),
                         "final_val_loss": float(hist["val_loss"].iloc[-1]), "target_scale": "log1p(SalePrice)"},
            "training_time_seconds": times}
    save_json(meta, resolve("models/training_metadata.json"))
    figs = visualize.plot_training_figures(run_id, s, hist, times, best_epoch, cfg)
    meta["saved_figures"] = figs
    print(f"[TRAIN] MLP ({backend['backend_key']}): {model.n_parameters:,} tham số | epochs={len(hist)} | best_epoch={best_epoch} | val_MSE(log)={best_val:.5f}")
    return {k: meta[k] for k in ("training", "training_time_seconds", "saved_figures")} | {"n_parameters": model.n_parameters}
