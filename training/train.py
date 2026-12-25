"""训练 + INT8 量化 + 导出固件所需的全部产物。

用法：
    python training/train.py --data ~/data/cwru [--download]

产物：
    training/artifacts/model.tflite       INT8 全整型模型
    training/artifacts/metrics.json       Python 端（float / INT8）评估指标
    training/artifacts/golden.json        MCU 测试向量的期望输出（逐条）
    firmware/model/model_data.{h,cc}      模型 C 数组
    firmware/model/model_config.h         归一化参数、量化参数、阈值
    firmware/model/test_vectors.{h,c}     编译进 Flash 的测试窗口
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

import cwru
import features as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
ART = ROOT / "training" / "artifacts"
FW_MODEL = ROOT / "firmware" / "model"

SEED = 20261225
Z_CLAMP = np.float32(16.0)
THRESHOLD_QUANTILE = 0.99
N_MCU_NORMAL = 100
N_MCU_FAULT = 100


# ----------------------------------------------------------------------------- 数据
def build_dataset(data_dir: pathlib.Path):
    normal = {"train": [], "val": [], "test": []}
    faults, fault_meta = [], []
    max_abs = 0.0
    for num, (cls, dia, load) in sorted(cwru.FILES.items()):
        sig = cwru.load_signal(data_dir, num)
        max_abs = max(max_abs, float(np.abs(sig).max()))
        q = F.to_int16(sig)
        if cls == "normal":
            n = len(q)
            a, b = int(n * 0.70), int(n * 0.85)  # 按时间连续切分，避免重叠窗口泄漏
            normal["train"].append(F.windows(q[:a], 256))
            normal["val"].append(F.windows(q[a:b], 512))
            normal["test"].append(F.windows(q[b:], 512))
        else:
            w = F.windows(q, 1024)
            faults.append(w)
            fault_meta += [(num, cls, dia, load)] * len(w)
    print(f"max |signal| after decimation: {max_abs:.2f} g (ADC range ±16 g)")
    normal = {k: np.concatenate(v) for k, v in normal.items()}
    return normal, np.concatenate(faults), fault_meta


def featurize(w: np.ndarray) -> np.ndarray:
    return np.stack([F.extract(x) for x in w]).astype(np.float32)


# ----------------------------------------------------------------------------- 模型
def build_model() -> tf.keras.Model:
    inp = tf.keras.Input(shape=(F.N_FEATURES,), name="features")
    x = tf.keras.layers.Dense(24, activation="relu")(inp)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    x = tf.keras.layers.Dense(6, activation="relu", name="bottleneck")(x)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    x = tf.keras.layers.Dense(24, activation="relu")(x)
    out = tf.keras.layers.Dense(F.N_FEATURES, name="recon")(x)
    return tf.keras.Model(inp, out, name="bearing_ae")


def quantize(model: tf.keras.Model, rep: np.ndarray) -> bytes:
    def rep_ds():
        for row in rep:
            yield [row[None, :].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_ds
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Runner:
    """严格复现固件中的量化与打分流程。"""

    def __init__(self, tflite: bytes):
        self.it = tf.lite.Interpreter(model_content=tflite)
        self.it.allocate_tensors()
        i, o = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.i_idx, self.o_idx = i["index"], o["index"]
        self.in_scale, self.in_zp = np.float32(i["quantization"][0]), int(i["quantization"][1])
        self.out_scale, self.out_zp = np.float32(o["quantization"][0]), int(o["quantization"][1])

    def quantize_input(self, z: np.ndarray) -> np.ndarray:
        v = z / self.in_scale
        r = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))  # 与 C roundf 一致（四舍五入远离 0）
        return np.clip(r + self.in_zp, -128, 127).astype(np.int8)

    def run(self, z: np.ndarray):
        q_in = self.quantize_input(z)
        self.it.set_tensor(self.i_idx, q_in[None, :])
        self.it.invoke()
        q_out = self.it.get_tensor(self.o_idx)[0].copy()
        y = (q_out.astype(np.float32) - np.float32(self.out_zp)) * self.out_scale
        zc = np.clip(z, -Z_CLAMP, Z_CLAMP)
        d = zc - y
        score = np.float32(np.mean(d * d, dtype=np.float32))
        return q_in, q_out, score

    def scores(self, Z: np.ndarray) -> np.ndarray:
        return np.array([self.run(z)[2] for z in Z], dtype=np.float32)


def metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    p = (s > thr).astype(int)
    return {
        "auc": float(roc_auc_score(y, s)),
        "f1": float(f1_score(y, p)),
        "precision": float(precision_score(y, p)),
        "recall": float(recall_score(y, p)),
        "fpr": float(((p == 1) & (y == 0)).sum() / max(1, (y == 0).sum())),
        "n": int(len(y)),
    }


# ----------------------------------------------------------------------------- 导出
def c_array(data, ctype: str, per_line: int = 16, fmt: str = "{}") -> str:
    items = [fmt.format(v) for v in data]
    lines = [", ".join(items[i:i + per_line]) for i in range(0, len(items), per_line)]
    return "  " + ",\n  ".join(lines)


def f32(v) -> str:
    s = f"{float(v):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def export_c(tflite: bytes, mu, inv_sigma, runner: Int8Runner, thr: float, vecs, labels):
    FW_MODEL.mkdir(parents=True, exist_ok=True)
    hdr = "/* 由 training/train.py 自动生成，请勿手改。 */\n"
    (FW_MODEL / "model_data.h").write_text(
        hdr + "#pragma once\n\nextern const unsigned char g_model_data[];\nextern const unsigned int g_model_data_len;\n")
    (FW_MODEL / "model_data.cc").write_text(
        hdr + '#include "model_data.h"\n\n'
        f"alignas(16) const unsigned char g_model_data[] = {{\n{c_array(tflite, 'u8', 16, '0x{:02x}')}\n}};\n"
        f"const unsigned int g_model_data_len = {len(tflite)};\n")

    (FW_MODEL / "model_config.h").write_text(
        hdr + "#pragma once\n\n"
        f"#define VE_N_FEATURES {F.N_FEATURES}\n"
        f"#define VE_INPUT_SCALE {f32(runner.in_scale)}\n#define VE_INPUT_ZP {runner.in_zp}\n"
        f"#define VE_OUTPUT_SCALE {f32(runner.out_scale)}\n#define VE_OUTPUT_ZP {runner.out_zp}\n"
        f"#define VE_THRESHOLD {f32(thr)}\n#define VE_Z_CLAMP {f32(Z_CLAMP)}\n\n"
        f"static const float VE_FEAT_MEAN[VE_N_FEATURES] = {{\n{c_array([f32(v) for v in mu], '', 6)}\n}};\n"
        f"static const float VE_FEAT_INV_STD[VE_N_FEATURES] = {{\n{c_array([f32(v) for v in inv_sigma], '', 6)}\n}};\n")

    (FW_MODEL / "test_vectors.h").write_text(
        hdr + "#pragma once\n#include <stdint.h>\n\n"
        f"#define VE_N_TEST_VECTORS {len(vecs)}\n#define VE_WINDOW {F.N}\n\n"
        "#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        "extern const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW];\n"
        "extern const uint8_t g_test_labels[VE_N_TEST_VECTORS];\n"
        "#ifdef __cplusplus\n}\n#endif\n")
    rows = ",\n".join("  {" + ",".join(str(int(v)) for v in w) + "}" for w in vecs)
    (FW_MODEL / "test_vectors.c").write_text(
        hdr + '#include "test_vectors.h"\n\n'
        f"const int16_t g_test_vectors[VE_N_TEST_VECTORS][VE_WINDOW] = {{\n{rows}\n}};\n"
        f"const uint8_t g_test_labels[VE_N_TEST_VECTORS] = {{\n{c_array(labels, '', 32)}\n}};\n")


# ----------------------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("~/data/cwru").expanduser())
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--epochs", type=int, default=300)
    args = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)

    if args.download:
        cwru.download(args.data)

    normal, fault_w, fault_meta = build_dataset(args.data)
    print({k: len(v) for k, v in normal.items()}, "faults:", len(fault_w))

    X = {k: featurize(v) for k, v in normal.items()}
    Xf = featurize(fault_w)

    mu = X["train"].mean(axis=0).astype(np.float32)
    inv_sigma = (1.0 / (X["train"].std(axis=0) + 1e-6)).astype(np.float32)
    Z = {k: ((v - mu) * inv_sigma).astype(np.float32) for k, v in X.items()}
    Zf = ((Xf - mu) * inv_sigma).astype(np.float32)

    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    model.fit(Z["train"], Z["train"], validation_data=(Z["val"], Z["val"]),
              epochs=args.epochs, batch_size=64, verbose=0, shuffle=True,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True)])

    tflite = quantize(model, Z["train"])
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "model.tflite").write_bytes(tflite)
    runner = Int8Runner(tflite)

    # 阈值：只用正常验证集（无监督设定）
    val_scores = runner.scores(Z["val"])
    thr = float(np.quantile(val_scores, THRESHOLD_QUANTILE))

    # 全量测试集评估（float 与 INT8 对比）
    Zt = np.concatenate([Z["test"], Zf])
    yt = np.concatenate([np.zeros(len(Z["test"])), np.ones(len(Zf))]).astype(int)
    s_int8 = runner.scores(Zt)
    rec = model.predict(Zt, verbose=0)
    s_float = np.mean((np.clip(Zt, -Z_CLAMP, Z_CLAMP) - rec) ** 2, axis=1)
    val_float = np.mean((Z["val"] - model.predict(Z["val"], verbose=0)) ** 2, axis=1)
    thr_float = float(np.quantile(val_float, THRESHOLD_QUANTILE))

    per_class = {}
    pf = s_int8[len(Z["test"]):] > thr
    for cls in ("IR", "B", "OR"):
        for dia in (7, 14, 21):
            m = np.array([c == cls and d == dia for _, c, d, _ in fault_meta])
            per_class[f"{cls}{dia:03d}"] = float(pf[m].mean())

    # MCU 测试向量：正常 / 故障各 100 条，固定随机种子，打乱顺序
    ni = np.linspace(0, len(normal["test"]) - 1, N_MCU_NORMAL).round().astype(int)
    fi = np.sort(rng.choice(len(fault_w), N_MCU_FAULT, replace=False))
    vecs = np.concatenate([normal["test"][ni], fault_w[fi]])
    labels = np.array([0] * N_MCU_NORMAL + [1] * N_MCU_FAULT, dtype=np.uint8)
    order = rng.permutation(len(vecs))
    vecs, labels = vecs[order], labels[order]

    golden = []
    for i, (w, lab) in enumerate(zip(vecs, labels)):
        f = F.extract(w)
        z = ((f - mu) * inv_sigma).astype(np.float32)
        q_in, q_out, score = runner.run(z)
        golden.append({"seq": i, "label": int(lab), "features": [float(v) for v in f],
                       "q_in": q_in.tolist(), "q_out": q_out.tolist(),
                       "score": float(score), "anomaly": bool(score > thr)})
    g_scores = np.array([g["score"] for g in golden])

    out = {
        "seed": SEED,
        "threshold": thr,
        "threshold_quantile": THRESHOLD_QUANTILE,
        "counts": {"train": len(Z["train"]), "val": len(Z["val"]), "test_normal": len(Z["test"]), "test_fault": len(Zf)},
        "model_bytes": len(tflite),
        "params": int(model.count_params()),
        "float": metrics(yt, s_float, thr_float),
        "int8": metrics(yt, s_int8, thr),
        "int8_recall_per_fault": per_class,
        "mcu_vectors": metrics(labels.astype(int), g_scores, thr),
        "quant": {"in_scale": float(runner.in_scale), "in_zp": runner.in_zp,
                  "out_scale": float(runner.out_scale), "out_zp": runner.out_zp},
    }
    (ART / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    (ART / "golden.json").write_text(json.dumps({"threshold": thr, "vectors": golden}))
    export_c(tflite, mu, inv_sigma, runner, thr, vecs, labels)
    print(json.dumps({k: out[k] for k in ("threshold", "counts", "model_bytes", "params", "float", "int8",
                                          "int8_recall_per_fault", "mcu_vectors")}, indent=2))


if __name__ == "__main__":
    main()
