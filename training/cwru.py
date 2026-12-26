"""CWRU 轴承数据集下载与加载。

注意：CWRU 的正常基线数据只有 48 kHz 采样，因此故障数据也选用 48 kHz 驱动端数据，
统一抽取到 12 kHz，避免“采样率不同”泄漏成可被模型利用的特征。
"""
from __future__ import annotations

import pathlib
import time
import urllib.request

import numpy as np
import scipy.io
import scipy.signal

BASE_URL = "https://engineering.case.edu/sites/default/files/{num}.mat"
FS_RAW = 48_000
DECIMATE = 4
FS = FS_RAW // DECIMATE  # 12 kHz

# 文件号 -> (类别, 故障直径 mil, 负载 hp)
FILES: dict[int, tuple[str, int, int]] = {
    97: ("normal", 0, 0), 98: ("normal", 0, 1), 99: ("normal", 0, 2), 100: ("normal", 0, 3),
}
for cls, d, nums in [
    ("IR", 7, [109, 110, 111, 112]), ("B", 7, [122, 123, 124, 125]), ("OR", 7, [135, 136, 137, 138]),
    ("IR", 14, [174, 175, 176, 177]), ("B", 14, [189, 190, 191, 192]), ("OR", 14, [201, 202, 203, 204]),
    ("IR", 21, [213, 214, 215, 217]), ("B", 21, [226, 227, 228, 229]), ("OR", 21, [238, 239, 240, 241]),
]:
    for load, n in enumerate(nums):
        FILES[n] = (cls, d, load)


def _valid(path: pathlib.Path) -> bool:
    try:
        mat = scipy.io.loadmat(path)
        return any(k.endswith("_DE_time") for k in mat)
    except Exception:
        return False


def download(data_dir: pathlib.Path, retries: int = 4) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for num in FILES:
        path = data_dir / f"{num}.mat"
        for attempt in range(retries):
            if path.exists() and _valid(path):
                break
            print(f"downloading {num}.mat (attempt {attempt + 1})")
            try:
                urllib.request.urlretrieve(BASE_URL.format(num=num), path)
            except Exception as exc:
                print(f"  download {num}.mat failed ({exc}), retrying...")
                path.unlink(missing_ok=True)
            time.sleep(1.0)
        else:
            raise RuntimeError(f"failed to download valid {num}.mat")


def load_signal(data_dir: pathlib.Path, num: int) -> np.ndarray:
    """读取驱动端加速度信号（单位 g），并抽取到 12 kHz，返回 float32。"""
    mat = scipy.io.loadmat(data_dir / f"{num}.mat")
    keys = [k for k in mat if k.endswith("_DE_time")]
    preferred = f"X{num:03d}_DE_time"
    if preferred in mat:
        key = preferred
    elif len(keys) == 1:  # 例如 174.mat 内部变量名为 X173
        key = keys[0]
    else:
        raise KeyError(f"{num}.mat: ambiguous DE channels {keys}")
    x = mat[key].astype(np.float64).ravel()
    y = scipy.signal.decimate(x, DECIMATE, ftype="fir", zero_phase=True)
    return y.astype(np.float32)
