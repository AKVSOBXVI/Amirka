#!/usr/bin/env python3
"""Train, calibrate (temperature scaling), evaluate, and export `model_gender_q.tflite`.

Output contract (matches Android `LiteRtGenderClassifier` in `GenderClassifier.kt`):
- Input tensor:  RGB float32 [1, IMG_SIZE, IMG_SIZE, 3], IMG_SIZE in {112, 224}
- Normalization: `zero_to_one` ([0, 1]) OR `minus_one_to_one` ([-1, 1])
- Output tensor: explicit 2-class probabilities/logits `[male, female]`
                 (`index 0 = male`, `index 1 = female`)
- Sidecar JSON:  `model_gender_calibration.json` with `inputSize`, `normalization`,
                 `temperature`, `maleIndex`, `femaleIndex`, `femaleDecisionThreshold`,
                 `channelOrder`, and held-out validation metrics.

Expected dataset directory layout (balanced real face images; never synthetic):
  dataset/
    train/
      male/   *.jpg|*.png
      female/ *.jpg|*.png
    val/
      male/   *.jpg|*.png
      female/ *.jpg|*.png
    test/
      male/   *.jpg|*.png
      female/ *.jpg|*.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import tensorflow as tf
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score

MALE_INDEX = 0
FEMALE_INDEX = 1
CLASS_NAMES = ["male", "female"]
FIXED_CROP_MARGIN_FACTOR = 1.24


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def align_and_crop_face_rgb(
    image_bgr: np.ndarray,
    bbox_xywh: Tuple[int, int, int, int],
    left_eye: Optional[Tuple[float, float]],
    right_eye: Optional[Tuple[float, float]],
    output_size: int,
    margin_factor: float = FIXED_CROP_MARGIN_FACTOR,
) -> np.ndarray:
    """Crops face with fixed padding margin and rotates to level eye landmarks (RGB output)."""
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = bbox_xywh
    cx = x + bw * 0.5
    cy = y + bh * 0.5
    side = max(bw, bh) * margin_factor

    angle_deg = 0.0
    if left_eye is not None and right_eye is not None:
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        if abs(dx) > 1e-3 or abs(dy) > 1e-3:
            if dx < 0:
                dx, dy = -dx, -dy
            angle_deg = float(np.clip(math.degrees(math.atan2(dy, dx)), -45.0, 45.0))

    rot = cv2.getRotationMatrix2D((cx, cy), angle_deg, output_size / max(side, 1.0))
    rot[0, 2] += (output_size * 0.5) - cx
    rot[1, 2] += (output_size * 0.5) - cy
    aligned_bgr = cv2.warpAffine(
        image_bgr,
        rot,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(128, 128, 128),
    )
    if aligned_bgr.shape[0] != output_size or aligned_bgr.shape[1] != output_size:
        aligned_bgr = cv2.resize(aligned_bgr, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)


def collect_balanced_split(split_dir: Path, balance: bool, seed: int) -> Tuple[List[str], List[int]]:
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    male_files = sorted(str(p) for p in (split_dir / "male").rglob("*") if p.suffix.lower() in exts)
    female_files = sorted(str(p) for p in (split_dir / "female").rglob("*") if p.suffix.lower() in exts)
    if not male_files or not female_files:
        raise ValueError(
            f"Split '{split_dir}' must contain non-empty 'male/' and 'female/' subdirectories. "
            f"Found male={len(male_files)}, female={len(female_files)}."
        )
    rng = random.Random(seed)
    if balance and len(male_files) != len(female_files):
        target = max(len(male_files), len(female_files))
        if len(male_files) < target:
            male_files = male_files + rng.choices(male_files, k=target - len(male_files))
        if len(female_files) < target:
            female_files = female_files + rng.choices(female_files, k=target - len(female_files))

    paths = male_files + female_files
    labels = [MALE_INDEX] * len(male_files) + [FEMALE_INDEX] * len(female_files)
    paired = list(zip(paths, labels))
    rng.shuffle(paired)
    return [p for p, _ in paired], [y for _, y in paired]


def apply_side_lighting(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Applies directional left/right shadow ramp simulating strong side lighting."""
    h, w = img_u8.shape[:2]
    ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)
    if rng.random() < 0.5:
        ramp = 1.0 - ramp
    strength = float(rng.uniform(0.30, 0.72))
    shade = (1.0 - strength) + strength * ramp
    shade_3c = shade[None, :, None]
    out = np.clip(img_u8.astype(np.float32) * shade_3c, 0, 255)
    return out.astype(np.uint8)


def apply_mild_blur(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if rng.random() < 0.5:
        k = int(rng.choice([3, 5]))
        sigma = float(rng.uniform(0.4, 1.4))
        return cv2.GaussianBlur(img_u8, (k, k), sigmaX=sigma)
    # Mild horizontal/vertical motion blur
    k = int(rng.choice([3, 5]))
    kernel = np.zeros((k, k), dtype=np.float32)
    if rng.random() < 0.5:
        kernel[k // 2, :] = 1.0 / k
    else:
        kernel[:, k // 2] = 1.0 / k
    return cv2.filter2D(img_u8, -1, kernel)


def apply_yaw_roll_warp(img_u8: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulates roll rotation (-25..+25 deg) and mild yaw perspective skew."""
    h, w = img_u8.shape[:2]
    roll_deg = float(rng.uniform(-25.0, 25.0))
    scale = float(rng.uniform(0.92, 1.08))
    rot = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), roll_deg, scale)
    warped = cv2.warpAffine(
        img_u8, rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    if rng.random() < 0.65:
        yaw_shift = float(rng.uniform(-0.10, 0.10)) * w
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        if yaw_shift >= 0:
            dst = np.float32([[yaw_shift, 0], [w, yaw_shift * 0.35], [w, h - yaw_shift * 0.35], [yaw_shift, h]])
        else:
            s = -yaw_shift
            dst = np.float32([[0, s * 0.35], [w - s, 0], [w - s, h], [0, h - s * 0.35]])
        mat = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(warped, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return warped


def normalize_rgb(img_u8: np.ndarray, norm_mode: str) -> np.ndarray:
    arr = img_u8.astype(np.float32) / 255.0
    if norm_mode == "minus_one_to_one":
        return arr * 2.0 - 1.0
    return arr


def load_and_augment_py(
    path_bytes: bytes,
    label: int,
    img_size: int,
    norm_mode: str,
    training: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    path = path_bytes.decode("utf-8")
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
        rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)

    if training:
        rng = np.random.default_rng()
        if rng.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
        if rng.random() < 0.65:
            rgb = apply_yaw_roll_warp(rgb, rng)
        if rng.random() < 0.55:
            rgb = apply_side_lighting(rgb, rng)
        if rng.random() < 0.35:
            rgb = apply_mild_blur(rgb, rng)
        # Brightness / contrast jitter
        alpha = float(rng.uniform(0.82, 1.18))
        beta = float(rng.uniform(-18.0, 18.0))
        rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    x = normalize_rgb(rgb, norm_mode).astype(np.float32)
    y = np.array([1.0, 0.0] if int(label) == MALE_INDEX else [0.0, 1.0], dtype=np.float32)
    return x, y


def build_dataset(
    paths: List[str],
    labels: List[int],
    img_size: int,
    norm_mode: str,
    batch_size: int,
    training: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(min(len(paths), 8192), reshuffle_each_iteration=True)

    def _map(p: tf.Tensor, y: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img, onehot = tf.numpy_function(
            lambda pb, lbl: load_and_augment_py(pb, lbl, img_size, norm_mode, training),
            [p, y],
            [tf.float32, tf.float32],
        )
        img.set_shape((img_size, img_size, 3))
        onehot.set_shape((2,))
        return img, onehot

    return ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_logits_model(arch: str, img_size: int, dropout: float = 0.25) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(img_size, img_size, 3), name="rgb_input")
    if arch == "mobilenet_v3_small":
        # Note: include_preprocessing=False because normalization is done explicitly & consistently in Kotlin + Python.
        backbone = tf.keras.applications.MobileNetV3Small(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
            include_preprocessing=False,
            pooling="avg",
        )
    elif arch == "efficientnet_lite0":
        # EfficientNetB0 (Lite-compatible head/no-rescaling) for broad TF2.16+ availability.
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=(img_size, img_size, 3),
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )
    else:
        raise ValueError(f"Unsupported arch '{arch}'. Use 'mobilenet_v3_small' or 'efficientnet_lite0'.")

    x = backbone(inputs)
    x = tf.keras.layers.Dropout(dropout)(x)
    # Explicit 2-class logits: [male_logit, female_logit] (index 0 = male, index 1 = female)
    logits = tf.keras.layers.Dense(2, name="gender_logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=logits, name=f"ghadd_{arch}_{img_size}")


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(float(temperature), 0.05)
    scaled = logits / t
    scaled = scaled - np.max(scaled, axis=1, keepdims=True)
    exps = np.exp(scaled)
    return exps / np.maximum(np.sum(exps, axis=1, keepdims=True), 1e-8)


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    def nll(temp: float) -> float:
        probs = softmax_np(val_logits, temp)
        return float(log_loss(val_labels, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    res = minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def expected_calibration_error(probs_female: np.ndarray, labels: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(labels)
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs_female >= lo) & (probs_female < hi if i < bins - 1 else probs_female <= hi)
        if np.any(mask):
            conf = float(np.mean(probs_female[mask]))
            acc = float(np.mean(labels[mask]))
            ece += (np.sum(mask) / n) * abs(conf - acc)
    return float(ece)


def pick_decision_threshold(probs_female: np.ndarray, labels: np.ndarray) -> float:
    best_thr = 0.55
    best_f1 = -1.0
    for thr in np.linspace(0.50, 0.78, 29):
        preds = (probs_female >= thr).astype(int)
        tp = int(np.sum((preds == 1) & (labels == 1)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-6)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def export_tflite_with_check(
    logits_model: tf.keras.Model,
    rep_ds: tf.data.Dataset,
    quant: str,
    out_tflite_path: Path,
    temperature: float,
    img_size: int,
) -> Dict[str, object]:
    """Wraps logits model with temperature-scaled softmax [male, female] and converts to TFLite/LiteRT."""
    inp = tf.keras.Input(shape=(img_size, img_size, 3), name="rgb_input")
    raw_logits = logits_model(inp)
    scaled_logits = tf.keras.layers.Lambda(lambda z: z / tf.constant(temperature, dtype=tf.float32))(raw_logits)
    probs = tf.keras.layers.Softmax(name="gender_probs_male_female")(scaled_logits)
    export_model = tf.keras.Model(inp, probs, name="ghadd_gender_calibrated")

    converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if quant == "fp16":
        converter.target_spec.supported_types = [tf.float16]
    elif quant == "int8":
        def representative_dataset():
            count = 0
            for batch_x, _ in rep_ds:
                for sample in batch_x.numpy():
                    yield [sample[None, ...].astype(np.float32)]
                    count += 1
                    if count >= 300:
                        return
        converter.representative_dataset = representative_dataset
        # Keep float32 input/output tensors for drop-in compatibility with Android TensorBuffer float API.
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
    else:
        raise ValueError(f"Unsupported quant '{quant}'. Use 'int8' or 'fp16'.")

    tflite_bytes = converter.convert()
    out_tflite_path.write_bytes(tflite_bytes)

    # Sanity check exported TFLite shape & [male, female] sum-to-1 invariant
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]
    sample_in = np.full((1, img_size, img_size, 3), 0.5, dtype=np.float32)
    interpreter.set_tensor(in_det["index"], sample_in)
    interpreter.invoke()
    sample_out = interpreter.get_tensor(out_det["index"])[0]
    assert sample_out.shape == (2,), f"Expected output shape (2,), got {sample_out.shape}"
    assert np.all(np.isfinite(sample_out)), f"Non-finite TFLite outputs: {sample_out}"
    assert abs(float(np.sum(sample_out)) - 1.0) < 0.02, f"Output does not sum to 1: {sample_out}"

    return {
        "inputShape": [int(d) for d in in_det["shape"]],
        "outputShape": [int(d) for d in out_det["shape"]],
        "tfliteBytes": len(tflite_bytes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & export calibrated model_gender_q.tflite")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("ml_out"), type=Path)
    parser.add_argument("--arch", choices=["mobilenet_v3_small", "efficientnet_lite0"], default="mobilenet_v3_small")
    parser.add_argument("--img-size", choices=[112, 224], type=int, default=112)
    parser.add_argument("--norm", choices=["zero_to_one", "minus_one_to_one"], default="zero_to_one")
    parser.add_argument("--quant", choices=["int8", "fp16"], default="int8")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_paths, train_labels = collect_balanced_split(args.data_dir / "train", balance=True, seed=args.seed)
    val_paths, val_labels = collect_balanced_split(args.data_dir / "val", balance=False, seed=args.seed)
    test_paths, test_labels = collect_balanced_split(args.data_dir / "test", balance=False, seed=args.seed)
    print(f"Dataset counts -> train={len(train_paths)} (balanced), val={len(val_paths)}, test={len(test_paths)}")

    train_ds = build_dataset(train_paths, train_labels, args.img_size, args.norm, args.batch_size, training=True)
    val_ds = build_dataset(val_paths, val_labels, args.img_size, args.norm, args.batch_size, training=False)
    test_ds = build_dataset(test_paths, test_labels, args.img_size, args.norm, args.batch_size, training=False)

    model = build_logits_model(args.arch, args.img_size)
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=args.lr, weight_decay=1e-4),
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=0.03),
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    # Temperature scaling on validation logits
    val_logits = model.predict(val_ds)
    val_y = np.array(val_labels, dtype=np.int32)
    temperature = fit_temperature(val_logits, val_y)
    val_probs = softmax_np(val_logits, temperature)
    threshold = pick_decision_threshold(val_probs[:, FEMALE_INDEX], val_y)

    # Final held-out test metrics
    test_logits = model.predict(test_ds)
    test_y = np.array(test_labels, dtype=np.int32)
    test_probs_raw = softmax_np(test_logits, 1.0)
    test_probs_cal = softmax_np(test_logits, temperature)
    test_preds = (test_probs_cal[:, FEMALE_INDEX] >= threshold).astype(int)

    metrics = {
        "temperature": round(temperature, 4),
        "femaleDecisionThreshold": round(threshold, 3),
        "valLogLossCalibrated": round(float(log_loss(val_y, np.clip(val_probs, 1e-6, 1 - 1e-6))), 4),
        "testLogLossRaw": round(float(log_loss(test_y, np.clip(test_probs_raw, 1e-6, 1 - 1e-6))), 4),
        "testLogLossCalibrated": round(float(log_loss(test_y, np.clip(test_probs_cal, 1e-6, 1 - 1e-6))), 4),
        "testRocAuc": round(float(roc_auc_score(test_y, test_probs_cal[:, FEMALE_INDEX])), 4),
        "testEceBefore": round(expected_calibration_error(test_probs_raw[:, FEMALE_INDEX], test_y), 4),
        "testEceAfter": round(expected_calibration_error(test_probs_cal[:, FEMALE_INDEX], test_y), 4),
        "confusionMatrixMaleFemale": confusion_matrix(test_y, test_preds, labels=[MALE_INDEX, FEMALE_INDEX]).tolist(),
    }

    out_tflite = args.out_dir / "model_gender_q.tflite"
    export_info = export_tflite_with_check(model, val_ds, args.quant, out_tflite, temperature, args.img_size)

    calibration_payload = {
        "modelAsset": "model_gender_q.tflite",
        "arch": args.arch,
        "inputSize": args.img_size,
        "channelOrder": "RGB",
        "normalization": args.norm,
        "maleIndex": MALE_INDEX,
        "femaleIndex": FEMALE_INDEX,
        "labels": CLASS_NAMES,
        # Probabilities are already baked with temperature scaling in the exported graph; keep runtime T=1.0
        # so Kotlin does not apply temperature twice!
        "temperature": 1.0,
        "bakedTemperature": round(temperature, 4),
        "femaleDecisionThreshold": round(threshold, 3),
        "exportInfo": export_info,
        "metrics": metrics,
    }
    cal_path = args.out_dir / "model_gender_calibration.json"
    cal_path.write_text(json.dumps(calibration_payload, indent=2), encoding="utf-8")
    print(f"Exported: {out_tflite} ({export_info['tfliteBytes']} bytes)")
    print(f"Calibration: {cal_path}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
