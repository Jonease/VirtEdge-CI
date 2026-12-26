"""多模型无监督异常检测基线与 MCU 部署开销估算模块。

所有模型均严格在相同无泄漏特征矩阵 Z（已按训练集正常统计量标准化）上训练与打分，
并使用完全相同的跨折（LOLO / LOBO / LORO）无监督 q99 规则标定各自部署阈值：
  1. Time-4D Mahalanobis : 仅用 4 维时域特征（RMS/峭度/偏度/峰值因子），无 FFT，经典工业基线
  2. PCA-6               : 6 维线性主成分重构误差（与 AE 6 维瓶颈逐维度对齐）
  3. Mahalanobis-36      : 36 维 Ledoit-Wolf 收缩协方差马氏距离（经典多元统计强基线）
  4. Isolation Forest    : 100 棵孤立树（强非参数树集成基线）
  5. One-Class SVM (RBF) : RBF 核单类支持向量机（经典核方法基线）
  6. AE-FP32             : 36-24-12-6-12-24-36 浮点自编码器（本项目架构量化前上界）
  7. AE-INT8             : TFLite 全整型 INT8 量化自编码器（与 STM32F407 固件逐位一致）
"""
from __future__ import annotations

import os
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

Z_CLAMP = np.float32(16.0)


def build_ae(n_features: int = 36, bottleneck: int = 6) -> tf.keras.Model:
    """构建对称全连接自编码器（默认 36-24-12-6-12-24-36）。"""
    inp = tf.keras.Input(shape=(n_features,), name="features")
    x = tf.keras.layers.Dense(24, activation="relu")(inp)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    x = tf.keras.layers.Dense(bottleneck, activation="relu", name="bottleneck")(x)
    x = tf.keras.layers.Dense(12, activation="relu")(x)
    x = tf.keras.layers.Dense(24, activation="relu")(x)
    out = tf.keras.layers.Dense(n_features, name="recon")(x)
    return tf.keras.Model(inp, out, name=f"bearing_ae_b{bottleneck}")


def quantize_ae(model: tf.keras.Model, rep: np.ndarray) -> bytes:
    step = max(1, len(rep) // 1000)
    sub = rep[::step]

    def rep_ds():
        for row in sub:
            yield [row[None, :].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_ds
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Runner:
    """严格复现 firmware/src/inference.cc 的 INT8 量化输入、推理与 Z_CLAMP 重构打分。"""

    def __init__(self, tflite: bytes):
        self.tflite = tflite
        self.it = tf.lite.Interpreter(model_content=tflite)
        self.it.allocate_tensors()
        i, o = self.it.get_input_details()[0], self.it.get_output_details()[0]
        self.i_idx, self.o_idx = i["index"], o["index"]
        self.in_scale, self.in_zp = np.float32(i["quantization"][0]), int(i["quantization"][1])
        self.out_scale, self.out_zp = np.float32(o["quantization"][0]), int(o["quantization"][1])

    def quantize_input(self, z: np.ndarray) -> np.ndarray:
        v = z / self.in_scale
        r = np.sign(v) * np.floor(np.abs(v) + np.float32(0.5))
        return np.clip(r + self.in_zp, -128, 127).astype(np.int8)

    def run(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float32]:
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


def ae_float_scores(model: tf.keras.Model, Z: np.ndarray) -> np.ndarray:
    rec = model.predict(Z, verbose=0)
    return np.mean((np.clip(Z, -Z_CLAMP, Z_CLAMP) - rec) ** 2, axis=1).astype(np.float32)


class BaseDetector:
    name: str = "base"

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None) -> "BaseDetector":
        raise NotImplementedError

    def score(self, Z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def mcu_footprint(self, n_features: int = 36) -> dict[str, Any]:
        raise NotImplementedError


class Time4DMahalanobis(BaseDetector):
    name = "Time-4D"

    def __init__(self):
        self.lw = LedoitWolf(assume_centered=False)

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None):
        self.lw.fit(Z_tr[:, :4].astype(np.float64))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        d = self.lw.mahalanobis(Z[:, :4].astype(np.float64)) / 4.0
        return d.astype(np.float32)

    def mcu_footprint(self, n_features: int = 36) -> dict[str, Any]:
        return {
            "needs_fft": False,
            "params": 4 + 16,
            "model_bytes_est": (4 + 16) * 4,
            "macs_per_win": 20,
            "mcu_deployable": True,
            "note": "仅需 4 维时域统计与 4×4 精度矩阵，无需 FFT",
        }


class PCA6Detector(BaseDetector):
    name = "PCA-6"

    def __init__(self, n_components: int = 6):
        self.n_components = n_components
        self.pca: PCA | None = None

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None):
        k = min(self.n_components, Z_tr.shape[1], max(1, Z_tr.shape[0] - 1))
        self.pca = PCA(n_components=k, svd_solver="full")
        self.pca.fit(Z_tr.astype(np.float64))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        assert self.pca is not None
        Zc = np.clip(Z.astype(np.float64), -float(Z_CLAMP), float(Z_CLAMP))
        rec = self.pca.inverse_transform(self.pca.transform(Z.astype(np.float64)))
        return np.mean((Zc - rec) ** 2, axis=1).astype(np.float32)

    def mcu_footprint(self, n_features: int = 36) -> dict[str, Any]:
        k = self.n_components
        params = n_features * k + n_features
        return {
            "needs_fft": True,
            "params": params,
            "model_bytes_est": params * 4,
            "macs_per_win": 2 * n_features * k,
            "mcu_deployable": True,
            "note": "线性投影矩阵 W(36×6)，float32 即可轻量部署",
        }


class Mahalanobis36Detector(BaseDetector):
    name = "Mahalanobis-36"

    def __init__(self):
        self.lw = LedoitWolf(assume_centered=False)

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None):
        self.lw.fit(Z_tr.astype(np.float64))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        d = self.lw.mahalanobis(Z.astype(np.float64)) / float(Z.shape[1])
        return d.astype(np.float32)

    def mcu_footprint(self, n_features: int = 36) -> dict[str, Any]:
        params = n_features * n_features + n_features
        return {
            "needs_fft": True,
            "params": params,
            "model_bytes_est": params * 4,
            "macs_per_win": n_features * n_features + n_features,
            "mcu_deployable": True,
            "note": "36×36 精度矩阵（float32 约 5.3 KB），假设单峰高斯分布",
        }


class IsolationForestDetector(BaseDetector):
    name = "IForest-100"

    def __init__(self, seed: int = 20261225, n_estimators: int = 100):
        self.seed = seed
        self.n_estimators = n_estimators
        self.clf: IsolationForest | None = None

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None):
        self.clf = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=min(256, len(Z_tr)),
            random_state=self.seed,
            n_jobs=-1,
        )
        self.clf.fit(Z_tr.astype(np.float64))
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        assert self.clf is not None
        # decision_function 越小越异常，取负号使越大越异常
        return (-self.clf.decision_function(Z.astype(np.float64))).astype(np.float32)

    def mcu_footprint(self, n_features: int = 36) -> dict[str, Any]:
        nodes = int(sum(est.tree_.node_count for est in self.clf.estimators_)) if self.clf else 25000
        # 每节点至少需 feature(2B) + threshold(4B) + left(2B) + right(2B) ≈ 12 B
        return {
            "needs_fft": True,
            "params": nodes,
            "model_bytes_est": nodes * 12,
            "macs_per_win": self.n_estimators * 8,  # 每次比较而非乘加
            "mcu_deployable": False,
            "note": f"100 棵树约 {nodes:,} 节点（~{nodes * 12 // 1024} KB Flash），分支跳转不利于 MCU SIMD",
        }


class OCSVMDetector(BaseDetector):
    name = "OC-SVM(RBF)"

    def __init__(self, seed: int = 20261225, nu: float = 0.05, max_fit_samples: int = 4000):
        self.seed = seed
        self.nu = nu
        self.max_fit_samples = max_fit_samples
        self.clf: OneClassSVM | None = None

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None):
        X = Z_tr.astype(np.float64)
        if len(X) > self.max_fit_samples:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(X), size=self.max_fit_samples, replace=False)
            X = X[idx]
        self.clf = OneClassSVM(kernel="rbf", gamma="scale", nu=self.nu)
        self.clf.fit(X)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        assert self.clf is not None
        return (-self.clf.decision_function(Z.astype(np.float64))).astype(np.float32)

    def mcu_footprint(self, n_features: int = 36) -> dict[str, Any]:
        n_sv = int(len(self.clf.support_)) if self.clf is not None else 250
        params = n_sv * (n_features + 1)
        return {
            "needs_fft": True,
            "params": params,
            "model_bytes_est": params * 4,
            "macs_per_win": n_sv * n_features,
            "mcu_deployable": n_sv <= 300,
            "note": f"需存储 {n_sv} 个支持向量及逐点 expf() 核运算，模型体积随训练集线性增长",
        }


class AutoencoderPair:
    """训练一次自编码器并同时产出 AE-FP32 与 AE-INT8 两个评估实例。"""

    def __init__(self, *, n_features: int = 36, bottleneck: int = 6, epochs: int = 90,
                 batch_size: int = 256, seed: int = 20261225, patience: int = 12):
        self.n_features = n_features
        self.bottleneck = bottleneck
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.patience = patience
        self.model: tf.keras.Model | None = None
        self.tflite: bytes | None = None
        self.runner: Int8Runner | None = None

    def fit(self, Z_tr: np.ndarray, Z_va: np.ndarray | None = None) -> "AutoencoderPair":
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(self.seed)
        m = build_ae(self.n_features, self.bottleneck)
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", steps_per_execution=16)
        if Z_va is not None and len(Z_va) > 0:
            cb = [tf.keras.callbacks.EarlyStopping(patience=self.patience, restore_best_weights=True)]
            m.fit(Z_tr, Z_tr, validation_data=(Z_va, Z_va),
                  epochs=self.epochs, batch_size=self.batch_size, verbose=0, shuffle=True, callbacks=cb)
        else:
            m.fit(Z_tr, Z_tr, epochs=self.epochs, batch_size=self.batch_size, verbose=0, shuffle=True)
        self.model = m
        self.tflite = quantize_ae(m, Z_tr)
        self.runner = Int8Runner(self.tflite)
        return self

    def score_fp32(self, Z: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return ae_float_scores(self.model, Z)

    def score_int8(self, Z: np.ndarray) -> np.ndarray:
        assert self.runner is not None
        return self.runner.scores(Z)

    def footprint_fp32(self) -> dict[str, Any]:
        assert self.model is not None
        params = int(self.model.count_params())
        b = self.bottleneck
        macs = self.n_features * 24 + 24 * 12 + 12 * b + b * 12 + 12 * 24 + 24 * self.n_features
        return {
            "needs_fft": True,
            "params": params,
            "model_bytes_est": params * 4,
            "macs_per_win": macs,
            "mcu_deployable": True,
            "note": "float32 权重（无 CMSIS-NN INT8 SIMD 加速）",
        }

    def footprint_int8(self) -> dict[str, Any]:
        assert self.model is not None and self.tflite is not None
        params = int(self.model.count_params())
        b = self.bottleneck
        macs = self.n_features * 24 + 24 * 12 + 12 * b + b * 12 + 12 * 24 + 24 * self.n_features
        return {
            "needs_fft": True,
            "params": params,
            "model_bytes_est": len(self.tflite),
            "macs_per_win": macs,
            "mcu_deployable": True,
            "note": "TFLM + CMSIS-NN 全整型 INT8（STM32F407 实测 2,260 B Arena / ~18.6k cyc）",
        }
