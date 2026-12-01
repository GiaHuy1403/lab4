"""Điều phối toàn bộ pipeline LAB04 (`src/pipeline.py`): 6 bước thực nghiệm tuần tự."""
import argparse
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import data_loader, eda, evaluate, preprocess, report, train
from src.model import get_backend_info
from src.tracking import create_run, finish_run, update_progress, write_log
from src.utils import configure_console_utf8, load_config, set_global_seeds


def run_pipeline(skip_eda: bool = False, skip_train: bool = False, run_id: Optional[str] = None) -> Dict[str, Any]:
    """
    What: Chạy tuần tự Data -> EDA -> Preprocess -> Train -> Evaluate (+Model Summary) -> Report bằng 1 lệnh.
    Why: Tái lập, nhất quán, chống rò rỉ (AC11).
    Input: skip_eda, skip_train, run_id.
    Output: Dict tóm tắt phiên chạy.
    How: Với mỗi bước: gọi main(run_id), ghi progress/log; lỗi thì ghi FAILED và raise; finish_run được gọi đúng 1 lần.
    """
    configure_console_utf8()
    cfg = load_config()
    backend = get_backend_info(cfg)
    seed_info = set_global_seeds(cfg["data"]["random_state"], backend["backend_key"] == "torch")
    rid = create_run(run_id, {"seed_info": seed_info, "backend_info": backend})
    steps = [("DATA_LOADING", data_loader.main, False), ("EDA", eda.main, skip_eda), ("PREPROCESSING", preprocess.main, False),
             ("TRAINING", train.main, skip_train), ("EVALUATION", evaluate.main, False), ("REPORTING", report.main, False)]
    print(f"\n{'#' * 70}\n  LAB04 — MLP REGRESSION: AMES HOUSE PRICE PREDICTION\n{'#' * 70}\n[INFO] Run ID: {rid} | Backend MLP: {backend['mlp_backend']}")
    t0, done = time.perf_counter(), []
    try:
        for name, fn, skip in steps:
            if skip:
                update_progress(rid, name, "SKIPPED"); continue
            write_log(rid, name, "START", "Bắt đầu.")
            update_progress(rid, name, "SUCCESS", output_data=fn(rid)); done.append(name)
            write_log(rid, name, "SUCCESS", "Hoàn tất.")
        summary = {"run_id": rid, "seconds": round(time.perf_counter() - t0, 2), "completed_steps": done}
        finish_run(rid, "SUCCESS", summary)
        print(f"\n[OK] Hoàn tất trong {summary['seconds']}s | reports/, models/, docs/LAB_04_REPORT.md|html|pdf")
        return {**summary, "status": "SUCCESS"}
    except Exception as exc:
        write_log(rid, "PIPELINE", "FAILED", str(exc)); finish_run(rid, "FAILED"); traceback.print_exc(); raise


def main() -> None:
    """What: CLI argparse. Why: python run_lab04.py [--skip-eda] [--skip-train]. Input: sys.argv. Output: None. How: gọi run_pipeline."""
    ap = argparse.ArgumentParser(description="LAB04: MLP Regression — Ames House Prices")
    ap.add_argument("--skip-eda", action="store_true"); ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args(); run_pipeline(a.skip_eda, a.skip_train)


if __name__ == "__main__":
    main()
