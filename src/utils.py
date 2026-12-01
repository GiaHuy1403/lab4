"""Tiện ích dùng chung (`src/utils.py`) cho LAB04: cấu hình, đường dẫn, seed, JSON/CSV."""
import json
import random
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.yaml"


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """
    What: Đọc tệp cấu hình YAML trung tâm.
    Why: Mọi siêu tham số nằm ở một nơi, tránh hard-code trong mã nguồn.
    Input: path (Path) - đường dẫn tới config.yaml.
    Output: Dict cấu hình.
    How: yaml.safe_load với encoding utf-8.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path) -> Path:
    """
    What: Tạo thư mục (và thư mục cha) nếu chưa tồn tại.
    Why: Tránh FileNotFoundError khi lưu mô hình/biểu đồ/báo cáo.
    Input: path - đường dẫn thư mục.
    Output: Path đã tồn tại.
    How: Path.mkdir(parents=True, exist_ok=True).
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve(rel_path: str) -> Path:
    """
    What: Đổi đường dẫn tương đối trong config thành đường dẫn tuyệt đối từ ROOT_DIR.
    Why: Chạy được từ bất kỳ thư mục làm việc nào.
    Input: rel_path (str).
    Output: Path tuyệt đối.
    How: ROOT_DIR / rel_path.
    """
    return ROOT_DIR / rel_path


def make_run_id() -> str:
    """
    What: Sinh mã phiên chạy dạng YYYYMMDD_HHMMSS_xxxxxx.
    Why: Đồng bộ log/progress/figure/report của cùng một lần chạy.
    Input: Không.
    Output: str Run_ID.
    How: timestamp + 6 ký tự đầu của uuid4.
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def now_iso() -> str:
    """What: Thời điểm hiện tại dạng ISO-8601. Why: Ghi metadata. Input: Không. Output: str. How: datetime.now().astimezone().isoformat."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def set_global_seeds(seed: int = 42, use_torch: bool = False) -> Dict[str, Any]:
    """
    What: Cố định hạt giống ngẫu nhiên cho random, numpy và (tùy chọn) torch.
    Why: Tái lập kết quả thực nghiệm (Quy tắc 6).
    Input: seed (int), use_torch (bool) - chỉ import torch khi backend là torch.
    Output: Dict thông tin seed và phiên bản thư viện.
    How: random.seed, np.random.seed, torch.manual_seed (nếu use_torch).
    """
    random.seed(seed)
    np.random.seed(seed)
    info: Dict[str, Any] = {"seed": seed, "numpy": np.__version__, "torch": None}
    if use_torch:
        import torch
        torch.manual_seed(seed)
        info["torch"] = torch.__version__
    return info


def save_json(obj: Any, path) -> None:
    """
    What: Ghi đối tượng ra tệp JSON (utf-8, indent=4).
    Why: Lưu metrics/metadata dạng đọc được.
    Input: obj, path.
    Output: None.
    How: json.dump với default=str để xử lý kiểu numpy/Path.
    """
    ensure_dir(Path(path).parent)

    def _default(o):
        """
        What: Chuyển kiểu numpy/khác sang kiểu JSON được.
        Why: json.dump không tự xử lý np.integer/np.floating/ndarray.
        Input: o (đối tượng).
        Output: int | float | list | str.
        How: Kiểm tra isinstance rồi ép kiểu; mặc định str(o).
        """
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False, default=_default)


def load_json(path) -> Any:
    """
    What: Đọc tệp JSON.
    Why: Nạp lại metrics/metadata cho evaluate/report.
    Input: path.
    Output: Đối tượng Python.
    How: json.load.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(df: pd.DataFrame, path, index: bool = False) -> None:
    """
    What: Ghi DataFrame ra CSV UTF-8 có BOM.
    Why: Excel mở đúng tiếng Việt (giống các tệp CSV trong dự án mẫu).
    Input: df, path, index.
    Output: None.
    How: DataFrame.to_csv(encoding="utf-8-sig").
    """
    ensure_dir(Path(path).parent)
    df.to_csv(path, index=index, encoding="utf-8-sig")


def configure_console_utf8() -> None:
    """
    What: Ép stdout/stderr dùng UTF-8.
    Why: In tiếng Việt đúng trên Windows console.
    Input: Không.
    Output: None.
    How: reconfigure(encoding="utf-8") nếu có.
    """
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
