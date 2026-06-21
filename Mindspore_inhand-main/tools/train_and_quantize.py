#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Super Resolution Model: Train → Compress → Quantize → Deploy
=============================================================
Pipeline:
1. Create SRCNN model (TensorFlow/Keras)
2. Train on synthetic data
3. Weight pruning (compression)
4. Export ONNX
5. Convert ONNX → .ms with converter_lite 1.1.0 (WeightQuant INT8)
6. Deploy to Android assets
"""

import os
import sys
import time
import subprocess
import numpy as np
from PIL import Image

# ============================================================================
# Configuration
# ============================================================================
INPUT_SIZE = 96
SCALE_FACTOR = 3
OUTPUT_SIZE = INPUT_SIZE * SCALE_FACTOR  # 288
NUM_CHANNELS = 3

TRAIN_SAMPLES = 100
TRAIN_EPOCHS = 5
TRAIN_BATCH_SIZE = 8
LEARNING_RATE = 0.001
SPARSITY = 0.3  # 30% weight pruning

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONVERTER_DIR = os.path.join(SCRIPT_DIR, "converter-lite-1.1.0",
                              "mindspore-lite-1.1.0-converter-win-x64", "converter")
CONVERTER_EXE = os.path.join(CONVERTER_DIR, "converter_lite.exe")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
ASSETS_DIR = os.path.join(os.path.dirname(SCRIPT_DIR),
                           "superresolution", "src", "main", "assets")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def log(msg):
    print(msg, flush=True)


# ============================================================================
# Step 1: Create SRCNN Model (TensorFlow/Keras)
# ============================================================================
def create_srcnn_keras():
    """
    Create SRCNN model in Keras.
    Architecture: Conv(9x9,64)->ReLU->Conv(1x1,32)->ReLU->Conv(5x5,3)
    Input: bicubic-upscaled LR at OUTPUT_SIZE (288x288x3)
    Output: refined HR image (288x288x3)
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(OUTPUT_SIZE, OUTPUT_SIZE, NUM_CHANNELS), name="input")
    x = layers.Conv2D(64, kernel_size=9, padding='same', activation='relu',
                       kernel_initializer='he_normal', name='conv1')(inputs)
    x = layers.Conv2D(32, kernel_size=1, padding='same', activation='relu',
                       kernel_initializer='he_normal', name='conv2')(x)
    outputs = layers.Conv2D(NUM_CHANNELS, kernel_size=5, padding='same',
                             kernel_initializer='he_normal', name='conv3')(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="SRCNN")

    total_params = model.count_params()
    log(f"[Step 1] SRCNN model created (Keras)")
    log(f"  Architecture: Conv(9x9,64)->ReLU->Conv(1x1,32)->ReLU->Conv(5x5,3)")
    log(f"  Input:  {OUTPUT_SIZE}x{OUTPUT_SIZE}x{NUM_CHANNELS} (bicubic-upscaled LR)")
    log(f"  Output: {OUTPUT_SIZE}x{OUTPUT_SIZE}x{NUM_CHANNELS} (refined HR)")
    log(f"  Scale:  {SCALE_FACTOR}x")
    log(f"  Total params: {total_params:,}")
    log(f"  FP32 size:    {total_params * 4 / 1024:.1f} KB")
    return model


# ============================================================================
# Step 2: Generate Training Data & Train
# ============================================================================
def generate_training_pairs(num_samples=TRAIN_SAMPLES):
    """
    Generate synthetic LR-HR image pairs.
    SRCNN approach: LR is bicubic-upscaled to HR size, then fed to network.
    """
    log(f"\n[Step 2] Generating {num_samples} synthetic training pairs...")
    lr_images = []  # bicubic-upscaled to OUTPUT_SIZE (network input)
    hr_images = []  # ground truth at OUTPUT_SIZE

    for i in range(num_samples):
        # Create synthetic HR image with patterns
        hr = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE, NUM_CHANNELS), dtype=np.float32)
        for c in range(NUM_CHANNELS):
            gx = np.linspace(np.random.rand(), np.random.rand(), OUTPUT_SIZE)
            gy = np.linspace(np.random.rand(), np.random.rand(), OUTPUT_SIZE)
            gradient = np.outer(gy, gx)
            freq = np.random.randint(2, 12)
            pattern = np.sin(np.linspace(0, freq * np.pi, OUTPUT_SIZE))
            pattern = np.outer(pattern, pattern)
            # Add random noise for detail
            noise = np.random.randn(OUTPUT_SIZE, OUTPUT_SIZE).astype(np.float32) * 0.05
            hr[:, :, c] = np.clip(gradient * 0.5 + pattern * 0.4 + noise, 0, 1)

        # Downsample to LR then bicubic-upscale back
        hr_pil = Image.fromarray((hr * 255).astype(np.uint8))
        lr_pil = hr_pil.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
        lr_up_pil = lr_pil.resize((OUTPUT_SIZE, OUTPUT_SIZE), Image.BICUBIC)
        lr_up = np.array(lr_up_pil, dtype=np.float32) / 255.0

        lr_images.append(lr_up)   # HWC, 288x288x3
        hr_images.append(hr)      # HWC, 288x288x3

    lr_arr = np.array(lr_images)
    hr_arr = np.array(hr_images)
    log(f"  Generated {num_samples} pairs")
    log(f"  LR (upscaled) shape: {lr_arr.shape}")
    log(f"  HR (target) shape:   {hr_arr.shape}")
    return lr_arr, hr_arr


def train_model(model, lr_images, hr_images):
    """Train the SRCNN model with TensorFlow."""
    import tensorflow as tf

    log(f"\n[Step 2b] Training SRCNN for {TRAIN_EPOCHS} epochs...")
    log(f"  Learning rate: {LEARNING_RATE}")
    log(f"  Batch size: {TRAIN_BATCH_SIZE}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='mse',
        metrics=['mae']
    )

    start_time = time.time()
    history = model.fit(
        lr_images, hr_images,
        epochs=TRAIN_EPOCHS,
        batch_size=TRAIN_BATCH_SIZE,
        verbose=1
    )
    total_time = time.time() - start_time

    final_loss = history.history['loss'][-1]
    log(f"  Training complete in {total_time:.1f}s")
    log(f"  Final loss (MSE): {final_loss:.6f}")
    return model


# ============================================================================
# Step 3: Model Compression (Weight Pruning)
# ============================================================================
def compress_model(model, sparsity=SPARSITY):
    """Apply weight pruning to compress the model."""
    log(f"\n[Step 3] Weight pruning (sparsity={sparsity:.0%})...")

    total_params = 0
    pruned_params = 0

    for layer in model.layers:
        if isinstance(layer, type(model.layers[0])) or hasattr(layer, 'kernel'):
            try:
                weights = layer.get_weights()
                if len(weights) > 0 and len(weights[0].shape) >= 2:
                    w = weights[0]
                    flat = np.abs(w.flatten())
                    threshold = np.percentile(flat, sparsity * 100)
                    mask = np.abs(w) >= threshold
                    w_pruned = w * mask
                    weights[0] = w_pruned
                    layer.set_weights(weights)

                    total_params += w.size
                    pruned_params += int(np.sum(~mask))
                    orig_kb = w.size * 4 / 1024
                    log(f"  {layer.name}: {w.shape} ({orig_kb:.1f}KB)")
            except Exception as e:
                pass

    if total_params > 0:
        actual_sparsity = pruned_params / total_params
        log(f"  Total weight params: {total_params:,}")
        log(f"  Pruned (zeroed):     {pruned_params:,}")
        log(f"  Actual sparsity:     {actual_sparsity:.2%}")
        log(f"  Effective compression: {1/(1-actual_sparsity):.2f}x")

    return model


# ============================================================================
# Step 4: Simulated Quantization + Export ONNX
# ============================================================================
def quantize_and_export_onnx(model):
    """Apply simulated INT8 quantization to weights, then export to ONNX."""
    import tensorflow as tf
    import tf2onnx
    import onnx

    log(f"\n[Step 4] Simulated INT8 quantization + ONNX export...")

    # Apply simulated quantization (min-max INT8) to conv weights
    quantized_count = 0
    for layer in model.layers:
        if hasattr(layer, 'kernel'):
            try:
                weights = layer.get_weights()
                if len(weights) > 0 and len(weights[0].shape) >= 2:
                    w = weights[0]
                    w_min, w_max = w.min(), w.max()
                    if w_max - w_min > 0:
                        scale = (w_max - w_min) / 255.0
                        zero_point = -128 - w_min / scale
                        w_q = np.round(w / scale + zero_point)
                        w_q = np.clip(w_q, -128, 127).astype(np.int8)
                        w_dq = (w_q.astype(np.float32) - zero_point) * scale
                        weights[0] = w_dq
                        layer.set_weights(weights)

                        orig_kb = w.size * 4 / 1024
                        quant_kb = w.size * 1 / 1024
                        log(f"  {layer.name}: {orig_kb:.1f}KB -> {quant_kb:.1f}KB (simulated INT8)")
                        quantized_count += 1
            except Exception:
                pass

    log(f"  Quantized {quantized_count} weight tensors to simulated INT8")

    # Export to ONNX
    onnx_path = os.path.join(OUTPUT_DIR, "super_resolution.onnx")

    # Use tf2onnx to convert
    input_signature = [tf.TensorSpec([1, OUTPUT_SIZE, OUTPUT_SIZE, NUM_CHANNELS],
                                      tf.float32, name="input")]

    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=input_signature,
                                                 opset=13)
    onnx.save(onnx_model, onnx_path)

    size_kb = os.path.getsize(onnx_path) / 1024
    log(f"  ONNX exported: {onnx_path}")
    log(f"  ONNX size: {size_kb:.1f} KB")
    return onnx_path


# ============================================================================
# Step 5: Convert ONNX → .ms with converter_lite 1.1.0
# ============================================================================
def convert_to_ms(onnx_path):
    """Use converter_lite 1.1.0 to convert ONNX to .ms with WeightQuant INT8."""

    ms_output = os.path.join(OUTPUT_DIR, "super_resolution")

    # Create quantization config
    config_content = """[common_quant_param]
quant_type=WeightQuant
bit_num=8
min_quant_weight_size=0
min_quant_weight_channel=16
"""
    config_path = os.path.join(OUTPUT_DIR, "quant_config.cfg")
    with open(config_path, 'w') as f:
        f.write(config_content)

    log(f"\n[Step 5] Converting ONNX -> .ms with converter_lite 1.1.0...")
    log(f"  Config: WeightQuant INT8")
    log(f"  Input:  {onnx_path}")
    log(f"  Output: {ms_output}.ms")

    # Build environment with converter DLL directory in PATH
    env = os.environ.copy()
    if os.path.exists(CONVERTER_DIR):
        env['PATH'] = CONVERTER_DIR + os.pathsep + env.get('PATH', '')

    # Try with quantization config
    cmd = [CONVERTER_EXE, '--fmk=ONNX',
           f'--modelFile={onnx_path}',
           f'--outputFile={ms_output}',
           f'--configFile={config_path}']
    log(f"  Command: {' '.join(cmd)}")

    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    ret = result.returncode
    if result.stdout.strip():
        log(f"  stdout: {result.stdout.strip()}")
    if result.stderr.strip():
        log(f"  stderr: {result.stderr.strip()}")
    ms_file = ms_output + ".ms"

    if ret == 0 and os.path.exists(ms_file) and os.path.getsize(ms_file) > 1024:
        size_kb = os.path.getsize(ms_file) / 1024
        log(f"  SUCCESS (quantized): {ms_file} ({size_kb:.1f} KB)")
        return ms_file, True

    # Try without quantization
    log(f"  [WARN] Quantized conversion failed (ret={ret}), trying without quantization...")
    cmd2 = [CONVERTER_EXE, '--fmk=ONNX',
            f'--modelFile={onnx_path}',
            f'--outputFile={ms_output}']
    log(f"  Command: {' '.join(cmd2)}")
    result2 = subprocess.run(cmd2, env=env, capture_output=True, text=True)
    ret2 = result2.returncode
    if result2.stdout.strip():
        log(f"  stdout: {result2.stdout.strip()}")
    if result2.stderr.strip():
        log(f"  stderr: {result2.stderr.strip()}")

    if ret2 == 0 and os.path.exists(ms_file) and os.path.getsize(ms_file) > 1024:
        size_kb = os.path.getsize(ms_file) / 1024
        log(f"  SUCCESS (no quant): {ms_file} ({size_kb:.1f} KB)")
        return ms_file, False

    log(f"  [ERROR] ONNX conversion failed!")
    return None, False


# ============================================================================
# Step 6: Deploy to Android Assets
# ============================================================================
def deploy_to_assets(ms_file):
    """Copy .ms file to Android assets directory."""
    import shutil

    log(f"\n[Step 6] Deploying to Android assets...")
    target = os.path.join(ASSETS_DIR, "super_resolution.ms")

    os.makedirs(ASSETS_DIR, exist_ok=True)
    # Try copy, handle permission error (file may be locked by IDE)
    try:
        shutil.copy2(ms_file, target)
    except PermissionError:
        log(f"  [WARN] Permission denied, file may be locked. Trying alternative copy...")
        with open(ms_file, 'rb') as src, open(target, 'wb') as dst:
            dst.write(src.read())

    size_kb = os.path.getsize(target) / 1024
    log(f"  Deployed: {target}")
    log(f"  Size: {size_kb:.1f} KB")

    if size_kb > 1:
        log(f"  [OK] Model file is valid (>{1} KB)")
        return True
    else:
        log(f"  [FAIL] Model file is too small!")
        return False


# ============================================================================
# Main
# ============================================================================
def main():
    log("=" * 65)
    log("  Super Resolution: Train -> Compress -> Quantize -> Deploy")
    log("=" * 65)
    log(f"  Model:        SRCNN ({SCALE_FACTOR}x super resolution)")
    log(f"  Input (LR):   {INPUT_SIZE}x{INPUT_SIZE}x{NUM_CHANNELS}")
    log(f"  Output (HR):  {OUTPUT_SIZE}x{OUTPUT_SIZE}x{NUM_CHANNELS}")
    log(f"  Converter:    converter_lite 1.1.0 (Windows)")
    log(f"  Framework:    TensorFlow + tf2onnx + MindSpore Lite Converter")
    log(f"  Converter exists: {os.path.exists(CONVERTER_EXE)}")
    log("=" * 65)

    import tensorflow as tf
    log(f"  TensorFlow version: {tf.__version__}")

    # Step 1: Create model
    model = create_srcnn_keras()

    # Step 2: Train
    lr_images, hr_images = generate_training_pairs(TRAIN_SAMPLES)
    model = train_model(model, lr_images, hr_images)

    # Step 3: Compress (pruning)
    model = compress_model(model)

    # Step 4: Quantize + Export ONNX
    onnx_path = quantize_and_export_onnx(model)

    # Step 5: Convert ONNX → .ms
    ms_file, is_quantized = convert_to_ms(onnx_path)

    if ms_file and os.path.exists(ms_file):
        # Step 6: Deploy
        success = deploy_to_assets(ms_file)

        # Summary
        fp32_size = model.count_params() * 4 / 1024
        ms_size = os.path.getsize(ms_file) / 1024
        onnx_size = os.path.getsize(onnx_path) / 1024

        log(f"\n{'=' * 65}")
        log(f"  PIPELINE COMPLETE")
        log(f"{'=' * 65}")
        log(f"  Model:           SRCNN ({SCALE_FACTOR}x super resolution)")
        log(f"  FP32 size:       {fp32_size:.1f} KB")
        log(f"  ONNX size:       {onnx_size:.1f} KB")
        log(f"  .ms size:        {ms_size:.1f} KB")
        if ms_size > 0:
            log(f"  Size reduction:  {fp32_size / ms_size:.1f}x")
        log(f"  Compression:     Weight pruning ({SPARSITY:.0%} sparsity)")
        log(f"  Quantization:    {'WeightQuant INT8' if is_quantized else 'None (FP32)'}")
        log(f"  Deployed to:     {ASSETS_DIR}/super_resolution.ms")
        log(f"{'=' * 65}")
    else:
        log(f"\n[ERROR] Pipeline failed - could not produce .ms file")
        sys.exit(1)


if __name__ == '__main__':
    main()
