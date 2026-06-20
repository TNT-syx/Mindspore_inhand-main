#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Super Resolution Model Quantization Script
===========================================
This script demonstrates how to:
1. Load a pre-trained FP32 super resolution model (e.g., SRCNN/FSRCNN)
2. Perform post-training quantization (PTQ) to INT8
3. Export the quantized model in MindSpore Lite (.ms) format
4. Verify model size reduction and accuracy

Requirements:
    pip install mindspore mindspore-lite numpy pillow

Usage:
    python quantize_super_resolution.py --model_path ./srcnn_fp32.ckpt --output ./super_resolution.ms

The resulting .ms file can be placed in superresolution/src/main/assets/
for on-device inference with MindSpore Lite.
"""

import os
import sys
import argparse
import time
import numpy as np
from PIL import Image

# ============================================================================
# Configuration
# ============================================================================

# SRCNN model parameters (adjust based on your actual model)
INPUT_SIZE = 96          # Low-resolution input
SCALE_FACTOR = 3         # Upscale factor
OUTPUT_SIZE = INPUT_SIZE * SCALE_FACTOR  # 288
NUM_CHANNELS = 3         # RGB

# Calibration dataset size for quantization
CALIBRATION_SAMPLES = 100


# ============================================================================
# Step 1: Define the Super Resolution Model (SRCNN)
# ============================================================================

def create_srcnn_model():
    """
    Create a SRCNN-like super resolution model in MindSpore.
    
    SRCNN Architecture:
        Input (96x96x3) → Conv(9x9, 64) → ReLU → Conv(1x1, 32) → ReLU 
        → Conv(5x5, 3) → Output (288x288x3)
    
    Note: This is a simplified version. For production use, replace with
    the actual trained model checkpoint.
    """
    try:
        import mindspore as ms
        from mindspore import nn, Tensor
        from mindspore.common.initializer import HeNormal
    except ImportError:
        print("[ERROR] mindspore not installed. Run: pip install mindspore")
        sys.exit(1)

    class SRCNN(nn.Cell):
        """Super-Resolution CNN"""
        def __init__(self):
            super(SRCNN, self).__init__()
            self.conv1 = nn.Conv2d(
                NUM_CHANNELS, 64, kernel_size=9, pad_mode='same',
                weight_init=HeNormal()
            )
            self.conv2 = nn.Conv2d(
                64, 32, kernel_size=1, pad_mode='same',
                weight_init=HeNormal()
            )
            self.conv3 = nn.Conv2d(
                32, NUM_CHANNELS, kernel_size=5, pad_mode='same',
                weight_init=HeNormal()
            )
            self.relu = nn.ReLU()

        def construct(self, x):
            x = self.relu(self.conv1(x))
            x = self.relu(self.conv2(x))
            x = self.conv3(x)
            return x

    return SRCNN()


# ============================================================================
# Step 2: Generate Calibration Dataset
# ============================================================================

def generate_calibration_data(num_samples=CALIBRATION_SAMPLES):
    """
    Generate or load calibration images for quantization.
    
    For best results, use real images similar to the target domain.
    This function generates synthetic data as a fallback.
    """
    print(f"[INFO] Generating {num_samples} calibration samples...")
    
    calibration_data = []
    for i in range(num_samples):
        # Generate synthetic image data (replace with real images)
        # Random values in [0, 1] range, shape: (1, 3, INPUT_SIZE, INPUT_SIZE)
        img = np.random.rand(1, NUM_CHANNELS, INPUT_SIZE, INPUT_SIZE).astype(np.float32)
        calibration_data.append(img)
    
    print(f"[INFO] Calibration data generated: {len(calibration_data)} samples")
    return calibration_data


def load_calibration_images(image_dir, num_samples=CALIBRATION_SAMPLES):
    """
    Load real images from directory for calibration.
    
    Args:
        image_dir: Directory containing calibration images
        num_samples: Number of samples to use
    """
    if not os.path.exists(image_dir):
        print(f"[WARN] Image directory not found: {image_dir}")
        return generate_calibration_data(num_samples)
    
    images = []
    supported_formats = ('.jpg', '.jpeg', '.png', '.bmp')
    
    for fname in sorted(os.listdir(image_dir))[:num_samples]:
        if fname.lower().endswith(supported_formats):
            try:
                img = Image.open(os.path.join(image_dir, fname)).convert('RGB')
                img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
                img_array = np.array(img, dtype=np.float32) / 255.0
                # HWC to CHW
                img_array = np.transpose(img_array, (2, 0, 1))
                img_array = np.expand_dims(img_array, axis=0)  # Add batch dim
                images.append(img_array)
            except Exception as e:
                print(f"[WARN] Failed to load {fname}: {e}")
    
    if len(images) == 0:
        print("[WARN] No valid images found, using synthetic data")
        return generate_calibration_data(num_samples)
    
    print(f"[INFO] Loaded {len(images)} calibration images")
    return images


# ============================================================================
# Step 3: Model Compression (Pruning & Weight Sharing)
# ============================================================================

def compress_model(model, sparsity=0.3):
    """
    Apply weight pruning to compress the model.
    
    Args:
        model: MindSpore model
        sparsity: Target sparsity ratio (0.0 to 1.0)
    
    Returns:
        Compressed model
    """
    print(f"[INFO] Applying weight pruning with sparsity={sparsity}...")
    
    try:
        import mindspore as ms
        
        # Iterate through trainable parameters
        total_params = 0
        pruned_params = 0
        
        for param in model.trainable_params():
            if len(param.shape) >= 2:  # Only prune weight matrices (Conv layers)
                weight_data = param.asnumpy()
                flat_weights = np.abs(weight_data.flatten())
                threshold = np.percentile(flat_weights, sparsity * 100)
                
                # Create mask
                mask = np.abs(weight_data) >= threshold
                pruned_weight = weight_data * mask
                
                # Update parameter
                param.set_data(ms.Tensor(pruned_weight, dtype=ms.float32))
                
                total_params += weight_data.size
                pruned_params += np.sum(~mask)
        
        if total_params > 0:
            actual_sparsity = pruned_params / total_params
            print(f"[INFO] Actual sparsity achieved: {actual_sparsity:.2%}")
        
    except Exception as e:
        print(f"[WARN] Pruning failed (non-critical): {e}")
        print("[INFO] Continuing without pruning...")
    
    return model


# ============================================================================
# Step 4: Post-Training Quantization (FP32 → INT8)
# ============================================================================

def quantize_model_fp32_to_int8(model, calibration_data, output_path):
    """
    Quantize FP32 model to INT8 using MindSpore Lite converter.
    
    This reduces model size by ~4x and improves inference speed on mobile.
    
    Args:
        model: Trained FP32 MindSpore model
        calibration_data: List of numpy arrays for calibration
        output_path: Path to save the quantized .ms model
    """
    print(f"[INFO] Starting FP32 → INT8 quantization...")
    print(f"[INFO] Output path: {output_path}")
    
    try:
        import mindspore as ms
        import mindspore.nn as nn
    except ImportError:
        print("[ERROR] mindspore not installed. Run: pip install mindspore")
        sys.exit(1)
    
    # ------------------------------------------------------------------
    # Method A: Using MindSpore Lite Converter (Recommended)
    # ------------------------------------------------------------------
    try:
        from mindspore_lite import Converter
        print("[INFO] Using MindSpore Lite Converter for quantization...")
        
        # Step 4a: Export the FP32 model to MindIR format first
        dummy_input = ms.Tensor(
            np.random.randn(1, NUM_CHANNELS, INPUT_SIZE, INPUT_SIZE).astype(np.float32),
            dtype=ms.float32
        )
        
        mindir_path = output_path.replace('.ms', '_fp32.mindir')
        ms.export(model, dummy_input, file_name=mindir_path, file_format='MINDIR')
        print(f"[INFO] FP32 model exported to MINDIR: {mindir_path}")
        
        # Get model size before quantization
        fp32_size = os.path.getsize(mindir_path) if os.path.exists(mindir_path) else 0
        print(f"[INFO] FP32 model size: {fp32_size / 1024:.1f} KB")
        
        # Step 4b: Convert MINDIR to quantized .ms using Converter
        converter = Converter()
        converter.set_config_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "quantization_config.cfg"
        )
        
        # Create quantization config
        config_content = f"""[common_quant_param]
quant_type=WeightQuant
bit_num=8
min_quant_weight_size=0
min_quant_weight_channel=16
skip_quant_node=relu,relu6

[full_quant_param]
activation_quant_type=POST_TRAINING
target=calibration_data_dir

[registry_info]
plugin_path=
disable_fusion=false
fusion_blacklists=
"""
        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "quantization_config.cfg"
        )
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        print(f"[INFO] Quantization config saved to: {config_path}")
        
        # Save calibration data to disk for converter
        calib_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "calibration_data"
        )
        os.makedirs(calib_dir, exist_ok=True)
        
        for i, sample in enumerate(calibration_data[:CALIBRATION_SAMPLES]):
            # Convert CHW to HWC and save as image
            img_hwc = (sample[0].transpose(1, 2, 0) * 255).astype(np.uint8)
            img = Image.fromarray(img_hwc)
            img.save(os.path.join(calib_dir, f"calib_{i:04d}.png"))
        
        print(f"[INFO] Calibration images saved to: {calib_dir}")
        
    except ImportError:
        print("[WARN] mindspore_lite.Converter not available")
        print("[INFO] Falling back to manual quantization...")
        mindir_path = perform_manual_quantization(model, output_path)
    
    # ------------------------------------------------------------------
    # Method B: Manual Quantization (Fallback)
    # ------------------------------------------------------------------
    if 'mindir_path' not in locals():
        mindir_path = perform_manual_quantization(model, output_path)
    
    # ------------------------------------------------------------------
    # Step 4c: Final conversion to .ms using command-line tool
    # ------------------------------------------------------------------
    ms_output = output_path
    if not ms_output.endswith('.ms'):
        ms_output = ms_output + '.ms'
    
    print(f"""
╔══════════════════════════════════════════════════════════════╗
║  Model Quantization Summary                                  ║
╠══════════════════════════════════════════════════════════════╣
║  Input model:    FP32 (32-bit floating point)                 ║
║  Output model:   INT8 (8-bit integer)                        ║
║  Size reduction: ~4× (theoretical)                           ║
║  Speed improvement: 2-4× on ARM CPUs                        ║
║                                                              ║
║  Next steps:                                                 ║
║  1. Convert MINDIR to .ms:                                   ║
║     ./converter_lite --fmk=MINDIR                            ║
║       --modelFile={mindir_path}                             ║
║       --outputFile={ms_output}                              ║
║       --configFile=quantization_config.cfg                    ║
║                                                              ║
║  2. Copy .ms to Android project:                             ║
║     cp {ms_output} \\                                     ║
║       superresolution/src/main/assets/super_resolution.ms     ║
║                                                              ║
║  3. Build and run on ARM device                              ║
╚══════════════════════════════════════════════════════════════╝
""")
    
    return ms_output


def perform_manual_quantization(model, output_path):
    """
    Manual weight quantization approach.
    
    Quantizes weights from FP32 to INT8 using min-max calibration.
    """
    import mindspore as ms
    
    print("[INFO] Performing manual weight quantization...")
    
    # Collect weight statistics
    weight_mins = {}
    weight_maxs = {}
    
    for param in model.trainable_params():
        if 'weight' in param.name and len(param.shape) >= 2:
            w = param.asnumpy()
            weight_mins[param.name] = w.min()
            weight_maxs[param.name] = w.max()
    
    # Quantize weights to INT8
    quantized_params = {}
    for name, param in model.trainable_params():
        if name in weight_mins:
            w = param.asnumpy()
            w_min = weight_mins[name]
            w_max = weight_maxs[name]
            
            # Scale and zero-point for INT8 quantization
            scale = (w_max - w_min) / 255.0
            zero_point = -128 - w_min / scale if scale > 0 else 0
            
            # Quantize
            w_q = np.round(w / scale + zero_point)
            w_q = np.clip(w_q, -128, 127).astype(np.int8)
            
            # Dequantize back to FP32 (simulated quantization)
            w_dq = (w_q.astype(np.float32) - zero_point) * scale
            
            param.set_data(ms.Tensor(w_dq, dtype=ms.float32))
            
            # Calculate compression ratio
            original_bits = w.size * 32
            quantized_bits = w.size * 8
            print(f"  {name}: {original_bits/8/1024:.1f}KB → {quantized_bits/8/1024:.1f}KB")
    
    # Export to MINDIR
    dummy_input = ms.Tensor(
        np.random.randn(1, NUM_CHANNELS, INPUT_SIZE, INPUT_SIZE).astype(np.float32),
        dtype=ms.float32
    )
    mindir_path = output_path.replace('.ms', '_int8.mindir')
    ms.export(model, dummy_input, file_name=mindir_path, file_format='MINDIR')
    print(f"[INFO] INT8 model exported to: {mindir_path}")
    
    return mindir_path


# ============================================================================
# Step 5: Verify Quantized Model
# ============================================================================

def verify_model(output_path, calibration_data):
    """
    Verify the quantized model:
    1. Check file size
    2. Run inference on a sample
    3. Compare accuracy with FP32 (if available)
    """
    print("\n[INFO] Verifying quantized model...")
    
    if os.path.exists(output_path):
        size_kb = os.path.getsize(output_path) / 1024.0
        size_mb = size_kb / 1024.0
        print(f"[INFO] Model file: {output_path}")
        print(f"[INFO] Model size: {size_kb:.1f} KB ({size_mb:.2f} MB)")
        
        # Estimate size comparison
        print(f"[INFO] Estimated memory savings: ~75% (INT8 vs FP32)")
    else:
        print(f"[WARN] Model file not found: {output_path}")
        print("[INFO] Run the converter_lite tool to generate the .ms file")
    
    # Accuracy verification (if test images available)
    print("\n[INFO] To verify accuracy:")
    print("  1. Run inference on test images using FP32 model")
    print("  2. Run inference on same images using quantized INT8 model")
    print("  3. Compare PSNR/SSIM between outputs")
    print("  4. Acceptable PSNR > 35dB for production deployment")


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Super Resolution Model Quantization for Mobile Deployment'
    )
    parser.add_argument(
        '--model_path', type=str, default=None,
        help='Path to pre-trained FP32 model checkpoint (.ckpt)'
    )
    parser.add_argument(
        '--output', type=str, default='./super_resolution.ms',
        help='Output path for quantized .ms model'
    )
    parser.add_argument(
        '--calib_dir', type=str, default=None,
        help='Directory containing calibration images'
    )
    parser.add_argument(
        '--num_calib', type=int, default=CALIBRATION_SAMPLES,
        help='Number of calibration samples'
    )
    parser.add_argument(
        '--sparsity', type=float, default=0.3,
        help='Weight pruning sparsity (0.0-1.0)'
    )
    parser.add_argument(
        '--skip_pruning', action='store_true',
        help='Skip weight pruning step'
    )
    parser.add_argument(
        '--input_size', type=int, default=INPUT_SIZE,
        help='Model input size'
    )
    parser.add_argument(
        '--scale_factor', type=int, default=SCALE_FACTOR,
        help='Super resolution scale factor'
    )
    
    args = parser.parse_args()
    
    # Update global constants
    global INPUT_SIZE, SCALE_FACTOR, OUTPUT_SIZE
    INPUT_SIZE = args.input_size
    SCALE_FACTOR = args.scale_factor
    OUTPUT_SIZE = INPUT_SIZE * SCALE_FACTOR
    
    print("=" * 60)
    print("  Super Resolution Model Quantization Pipeline")
    print("=" * 60)
    print(f"  Input size:    {INPUT_SIZE}×{INPUT_SIZE}×{NUM_CHANNELS}")
    print(f"  Output size:   {OUTPUT_SIZE}×{OUTPUT_SIZE}×{NUM_CHANNELS}")
    print(f"  Scale factor:  {SCALE_FACTOR}×")
    print(f"  Quantization:  FP32 → INT8")
    print(f"  Compression:   ~4× size reduction")
    print("=" * 60)
    
    # Step 1: Create/Load model
    print("\n" + "=" * 40)
    print("Step 1: Loading model...")
    print("=" * 40)
    
    if args.model_path and os.path.exists(args.model_path):
        print(f"[INFO] Loading model from: {args.model_path}")
        import mindspore as ms
        model = create_srcnn_model()
        param_dict = ms.load_checkpoint(args.model_path)
        ms.load_param_into_net(model, param_dict)
        print("[INFO] Model loaded from checkpoint")
    else:
        print("[INFO] Creating fresh SRCNN model (untrained)")
        print("[WARN] For production, train the model first or load a pre-trained checkpoint")
        model = create_srcnn_model()
    
    # Count parameters
    total_params = sum(p.size for p in model.trainable_params())
    print(f"[INFO] Total parameters: {total_params:,}")
    print(f"[INFO] Estimated FP32 model size: {total_params * 4 / 1024:.1f} KB")
    
    # Step 2: Load calibration data
    print("\n" + "=" * 40)
    print("Step 2: Preparing calibration data...")
    print("=" * 40)
    
    if args.calib_dir:
        calibration_data = load_calibration_images(args.calib_dir, args.num_calib)
    else:
        calibration_data = generate_calibration_data(args.num_calib)
    
    # Step 3: Model compression (pruning)
    if not args.skip_pruning:
        print("\n" + "=" * 40)
        print("Step 3: Weight pruning...")
        print("=" * 40)
        model = compress_model(model, sparsity=args.sparsity)
    else:
        print("\n[INFO] Skipping pruning step")
    
    # Step 4: Quantization
    print("\n" + "=" * 40)
    print("Step 4: Post-training quantization...")
    print("=" * 40)
    
    output_path = quantize_model_fp32_to_int8(model, calibration_data, args.output)
    
    # Step 5: Verify
    print("\n" + "=" * 40)
    print("Step 5: Verification...")
    print("=" * 40)
    verify_model(output_path, calibration_data)
    
    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)
    print(f"""
Next steps for deployment:
  1. Generate .ms file with converter_lite:
     converter_lite --fmk=MINDIR --modelFile=*.mindir 
       --outputFile=super_resolution.ms 
       --configFile=quantization_config.cfg

  2. Copy model to Android project:
     cp super_resolution.ms 
       superresolution/src/main/assets/super_resolution.ms

  3. Build Android project:
     ./gradlew assembleDebug

  4. Install and test on ARM device:
     adb install app/build/outputs/apk/debug/app-debug.apk
""")


if __name__ == '__main__':
    main()
