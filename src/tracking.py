"""Theo dõi thực nghiệm (`src/tracking.py`): Run_ID, nhật ký .log, tiến độ .json, lịch sử thực nghiệm .csv."""
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils import ensure_dir, load_config, load_json, make_run_id, now_iso, resolve, save_json

EXPERIMENT_COLUMNS = ["Run_ID", "Timestamp", "Dataset_Name", "Dataset_Shape", "Model_Name", "Hyperparameters",
                      "Training_Time_Sec", "Test_MSE", "Test_RMSE", "Test_MAE", "Test_MAPE_Pct", "Test_R2", "Execution_Status"]


def _progress_path(run_id: str) -> Path:
    """
    What: Trả về đường dẫn progress_<run_id>.json.
    Why: Dùng chung cho create_run/update_progress/finish_run.
    Input: run_id.
    Output: Path.
    How: resolve(f"progress_results/progress_{run_id}.json").
    """
    return resolve(f"progress_results/progress_{run_id}.json")


def create_run(run_id: Optional[str] = None, metadata: Optional[Dict[str, Any]] = None) -> str:
    """
    What: Tạo phiên chạy mới và tệp tiến độ progress_<run_id>.json.
    Why: Đồng bộ log/progress/figure/report của cùng một lần chạy.
    Input: run_id (tùy chọn), metadata (dict môi trường).
    Output: run_id.
    How: Sinh Run_ID nếu chưa có; ghi JSON trạng thái RUNNING.
    """
    rid = run_id or make_run_id()
    ensure_dir(resolve("logs")); ensure_dir(resolve("progress_results"))
    save_json({"run_id": rid, "started_at": now_iso(), "status": "RUNNING", "metadata": metadata or {}, "steps": {}},
              _progress_path(rid))
    write_log(rid, "PIPELINE", "START", "Khởi tạo phiên thực nghiệm.")
    return rid


def write_log(run_id: str, step_name: str, status: str, message: str) -> Path:
    """
    What: Ghi một dòng nhật ký vào logs/pipeline_<run_id>.log.
    Why: Truy vết thực nghiệm.
    Input: run_id, step_name, status, message.
    Output: Path tệp log.
    How: Append dòng "timestamp | step | status | message" (UTF-8).
    """
    p = resolve(f"logs/pipeline_{run_id}.log"); ensure_dir(p.parent)
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} | {step_name} | {status} | {message}\n")
    return p


def update_progress(run_id: str, step_name: str, status: str, output_data: Any = None, error: Optional[str] = None) -> None:
    """
    What: Cập nhật trạng thái một bước trong progress_<run_id>.json.
    Why: Theo dõi tiến độ pipeline.
    Input: run_id, step_name, status, output_data, error.
    Output: None.
    How: Đọc-sửa-ghi JSON.
    """
    d = load_json(_progress_path(run_id))
    d["steps"][step_name] = {"status": status, "updated_at": now_iso(), "output": output_data, "error": error}
    save_json(d, _progress_path(run_id))


def finish_run(run_id: str, status: str, summary_data: Optional[Dict[str, Any]] = None) -> None:
    """
    What: Đóng phiên chạy (chỉ gọi đúng 1 lần).
    Why: Đánh dấu kết quả cuối cùng.
    Input: run_id, status, summary_data.
    Output: None.
    How: Ghi status/finished_at/summary vào JSON và một dòng log.
    """
    d = load_json(_progress_path(run_id))
    d.update({"status": status, "finished_at": now_iso(), "summary": summary_data or {}})
    save_json(d, _progress_path(run_id))
    write_log(run_id, "PIPELINE", status, "Kết thúc phiên thực nghiệm.")


def append_experiment_log(run_id: str, dataset_name: str, dataset_shape: str, model_name: str, hyperparameters: Dict[str, Any],
                          training_time: float, metrics: Dict[str, float], status: str = "SUCCESS") -> None:
    """
    What: Thêm một dòng vào lịch sử thực nghiệm (reports/metrics/experiment_history.csv và docs/experiment_logs.csv).
    Why: So sánh các lần chạy (Run_ID) theo thời gian.
    Input: run_id, dataset_name, dataset_shape, model_name, hyperparameters, training_time, metrics (MSE/RMSE/MAE/MAPE/R2), status.
    Output: None.
    How: Append CSV UTF-8-BOM; tự ghi header nếu tệp mới.
    """
    cfg = load_config()
    row = [run_id, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), dataset_name, dataset_shape, model_name,
           json.dumps(hyperparameters, ensure_ascii=False), round(float(training_time), 4),
           metrics.get("MSE"), metrics.get("RMSE"), metrics.get("MAE"), metrics.get("MAPE"), metrics.get("R2"), status]
    for rel in (cfg["paths"]["metrics_dir"] + "/experiment_history.csv", cfg["paths"]["experiment_log_csv"]):
        p = resolve(rel); ensure_dir(p.parent); new = not p.exists()
        with open(p, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(EXPERIMENT_COLUMNS)
            w.writerow(row)
