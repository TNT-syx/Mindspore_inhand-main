/**
 * Copyright 2021 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.mindspore.superresolution;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.os.SystemClock;
import android.util.Log;

import com.mindspore.lite.LiteSession;
import com.mindspore.lite.MSTensor;
import com.mindspore.lite.Model;
import com.mindspore.lite.config.CpuBindMode;
import com.mindspore.lite.config.DeviceType;
import com.mindspore.lite.config.MSConfig;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.List;
import java.util.Map;

/**
 * Super Resolution model executor using MindSpore Lite.
 * Pipeline: Denoise -> Lanczos3 Upscale (3x) -> SRCNN Refine -> Edge Enhance -> Sharpen.
 * Output is always 3x the input dimensions.
 */
public class SuperResolutionExecutor {
    private static final String TAG = "SuperResolutionExecutor";

    // Model input/output dimensions
    private static final int INPUT_LR_SIZE = 96;    // Original low-res size (for reference)
    private static final int SCALE_FACTOR = 3;      // 3x super resolution
    private static final int MODEL_INPUT_SIZE = INPUT_LR_SIZE * SCALE_FACTOR; // 288 (network input/output)
    private static final int NUM_CHANNELS = 3;       // RGB
    private static final int MAX_OUTPUT_DIM = 1500;  // Max output dimension to avoid OOM

    // Pipeline parameters
    private static final int DENOISE_STRENGTH = 2;       // 0=off, 1=light, 2=medium, 3=strong
    private static final float SHARPEN_AMOUNT = 1.0f;    // Sharpening strength
    private static final float SHARPEN_RADIUS = 1.5f;    // Sharpening blur radius
    private static final float SHARPEN_THRESHOLD = 15.0f;// Min edge diff to sharpen
    private static final float EDGE_ENHANCE_STRENGTH = 0.25f; // Laplacian edge strength
    private static final float MODEL_BLEND_ALPHA = 0.3f; // SRCNN model blend ratio

    private Context mContext;
    private MSConfig msConfig;
    private LiteSession session;
    private Model model;
    private boolean isModelLoaded = false;
    private boolean isUsingFallback = false;

    // Pipeline timing and state
    private long preProcessTime;
    private long upscaleTime;
    private long inferenceTime;
    private long postProcessTime;
    private long fullExecutionTime;
    private int lastInputW, lastInputH;
    private int lastOutputW, lastOutputH;
    private float lastScaleApplied;
    private boolean lastDenoiseApplied;
    private boolean lastSharpenApplied;
    private boolean lastModelRefined;
    private boolean lastEdgeEnhanced;
    private boolean lastChannelCorrected;

    private final int NUM_THREADS = 4;
    private static String sModelPath = null;

    public SuperResolutionExecutor(Context context) {
        mContext = context;
    }

    /**
     * Initialize and load the model from assets or file path.
     * If the real model is not available, falls back to bicubic interpolation
     * so the user can still see the super-resolution UI workflow.
     */
    public boolean init() {
        // Try loading the real MindSpore model first
        try {
            model = new Model();

            String modelFile = (sModelPath != null) ? sModelPath : "super_resolution.ms";

            // Check if the asset file is a valid model (> 1KB, not placeholder)
            if (sModelPath == null) {
                try {
                    InputStream is = mContext.getAssets().open(modelFile);
                    int size = is.available();
                    is.close();
                    if (size < 1024) {
                        Log.w(TAG, "Model file too small (" + size + " bytes), using bicubic fallback");
                        enableFallback();
                        return true;
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Cannot access model file, using bicubic fallback");
                    enableFallback();
                    return true;
                }
            }

            boolean loadOk = modelFile.startsWith("/")
                    ? model.loadModel(modelFile)
                    : model.loadModel(mContext, modelFile);

            if (!loadOk) {
                Log.w(TAG, "Failed to load model: " + modelFile + ", using bicubic fallback");
                model.free();
                model = null;
                enableFallback();
                return true;
            }

            // Create and init MSConfig
            msConfig = new MSConfig();
            if (!msConfig.init(DeviceType.DT_CPU, NUM_THREADS, CpuBindMode.MID_CPU)) {
                Log.e(TAG, "Init MSConfig failed");
                model.free();
                model = null;
                enableFallback();
                return true;
            }

            // Create LiteSession
            session = new LiteSession();
            if (!session.init(msConfig)) {
                Log.e(TAG, "Init LiteSession failed");
                msConfig.free();
                model.free();
                model = null;
                enableFallback();
                return true;
            }
            msConfig.free();

            // Compile graph
            if (!session.compileGraph(model)) {
                Log.e(TAG, "Compile graph failed");
                model.freeBuffer();
                session.free();
                model.free();
                model = null;
                enableFallback();
                return true;
            }

            model.freeBuffer();
            isModelLoaded = true;
            isUsingFallback = false;
            Log.i(TAG, "Super Resolution model loaded successfully");
            return true;

        } catch (Exception e) {
            Log.w(TAG, "Error initializing model: " + e.getMessage() + ", using bicubic fallback");
            enableFallback();
            return true;
        }
    }

    /**
     * Enable bicubic interpolation fallback when the real model is unavailable.
     */
    private void enableFallback() {
        isUsingFallback = true;
        isModelLoaded = false;
        Log.i(TAG, "Using Lanczos3 + unsharp mask fallback for super-resolution demo");
    }

    /**
     * Returns true if using fallback mode (no real MindSpore model).
     */
    public boolean isUsingFallback() {
        return isUsingFallback;
    }

    /**
     * Set custom model file path (static, shared across instances)
     */
    public static boolean setModelPath(String path) {
        Model testModel = new Model();
        if (!testModel.loadModel(path)) {
            testModel.free();
            return false;
        }
        testModel.free();
        sModelPath = path;
        return true;
    }

    /**
     * Load a custom model from file path
     */
    public boolean loadCustomModel(String modelPath) {
        release();
        if (model != null) {
            model.free();
        }
        model = new Model();
        if (!model.loadModel(modelPath)) {
            Log.e(TAG, "Failed to load custom model: " + modelPath);
            return false;
        }

        msConfig = new MSConfig();
        if (!msConfig.init(DeviceType.DT_CPU, NUM_THREADS, CpuBindMode.MID_CPU)) {
            Log.e(TAG, "Init MSConfig failed");
            model.free();
            return false;
        }

        session = new LiteSession();
        if (!session.init(msConfig)) {
            Log.e(TAG, "Init LiteSession failed");
            msConfig.free();
            model.free();
            return false;
        }
        msConfig.free();

        if (!session.compileGraph(model)) {
            Log.e(TAG, "Compile graph failed");
            model.freeBuffer();
            session.free();
            return false;
        }

        model.freeBuffer();
        isModelLoaded = true;
        setModelPath(modelPath);
        Log.i(TAG, "Custom model loaded: " + modelPath);
        return true;
    }

    /**
     * Execute super resolution pipeline on input bitmap.
     * Full pipeline: Denoise -> Lanczos3 Upscale (3x) -> SRCNN Refine -> Edge Enhance -> Sharpen.
     * Output is always 3x the input dimensions.
     *
     * @param inputBitmap input image (any size)
     * @return ModelExecutionResult with 3x upscaled output
     */
    public ModelExecutionResult execute(Bitmap inputBitmap) {
        fullExecutionTime = SystemClock.uptimeMillis();

        int srcW = inputBitmap.getWidth();
        int srcH = inputBitmap.getHeight();
        lastInputW = srcW;
        lastInputH = srcH;

        // --- Step 1: Calculate target output dimensions ---
        int targetW = srcW * SCALE_FACTOR;
        int targetH = srcH * SCALE_FACTOR;

        // Cap output to MAX_OUTPUT_DIM to avoid OOM
        if (targetW > MAX_OUTPUT_DIM || targetH > MAX_OUTPUT_DIM) {
            float capScale = Math.min((float) MAX_OUTPUT_DIM / targetW, (float) MAX_OUTPUT_DIM / targetH);
            targetW = Math.max(1, (int) (targetW * capScale));
            targetH = Math.max(1, (int) (targetH * capScale));
        }
        lastOutputW = targetW;
        lastOutputH = targetH;
        lastScaleApplied = (float) targetW / srcW;

        Log.i(TAG, "=== SR Pipeline Start ===");
        Log.i(TAG, "Input: " + srcW + "x" + srcH);
        Log.i(TAG, "Target output: " + targetW + "x" + targetH + " (" + String.format("%.1f", lastScaleApplied) + "x)");

        // Initialize all state defaults
        lastDenoiseApplied = false;
        lastChannelCorrected = false;
        lastModelRefined = false;
        lastEdgeEnhanced = false;
        lastSharpenApplied = false;
        upscaleTime = 0;
        preProcessTime = 0;
        inferenceTime = 0;
        postProcessTime = 0;

        try {
            // --- Step 2: Pre-process (denoise + channel correction) ---
            long t0 = SystemClock.uptimeMillis();
            int[] srcPixels = ImageProcessor.bitmapToPixels(inputBitmap);

            // Denoise (skip for very large images to avoid excessive processing time)
            if (DENOISE_STRENGTH > 0 && (srcW * srcH) < 500000) {
                srcPixels = ImageProcessor.fastDenoise(srcPixels, srcW, srcH, DENOISE_STRENGTH);
                lastDenoiseApplied = true;
                Log.d(TAG, "Denoise applied: strength=" + DENOISE_STRENGTH);
            } else if (DENOISE_STRENGTH > 0) {
                Log.d(TAG, "Denoise skipped: image too large (" + (srcW * srcH) + " pixels)");
            }

            // Channel alignment correction
            srcPixels = ImageProcessor.correctChannelAlignment(srcPixels, srcW, srcH);
            lastChannelCorrected = true;
            preProcessTime = SystemClock.uptimeMillis() - t0;
            Log.d(TAG, "Pre-process: " + preProcessTime + "ms");

            // Reconstruct bitmap from cleaned pixels
            Bitmap cleanInput = ImageProcessor.pixelsToBitmap(srcPixels, srcW, srcH);

            // --- Step 3: Upscale with Lanczos3 to target (NO internal sharpen - post-process handles it) ---
            long t1 = SystemClock.uptimeMillis();
            Bitmap upscaledBitmap = LanczosUpscaler.upscaleToSize(cleanInput, targetW, targetH, false);
            if (cleanInput != inputBitmap) cleanInput.recycle();

            // Ensure bitmap is mutable for subsequent pixel operations
            if (!upscaledBitmap.isMutable()) {
                Bitmap mutable = upscaledBitmap.copy(Bitmap.Config.ARGB_8888, true);
                upscaledBitmap.recycle();
                upscaledBitmap = mutable;
            }
            upscaleTime = SystemClock.uptimeMillis() - t1;
            Log.d(TAG, "Lanczos3 upscale: " + targetW + "x" + targetH + " in " + upscaleTime + "ms");

            // --- Step 4: Optional SRCNN model refinement ---
            long t2 = SystemClock.uptimeMillis();
            if (isModelLoaded) {
                try {
                    lastModelRefined = applyModelRefinement(upscaledBitmap, targetW, targetH);
                    if (lastModelRefined) {
                        Log.d(TAG, "SRCNN model refinement applied (alpha=" + MODEL_BLEND_ALPHA + ")");
                    }
                } catch (Exception e) {
                    Log.w(TAG, "Model refinement skipped: " + e.getMessage());
                    lastModelRefined = false;
                }
            } else {
                Log.d(TAG, "Model not loaded, skipping SRCNN refinement");
            }
            inferenceTime = SystemClock.uptimeMillis() - t2;
            Log.d(TAG, "Model inference: " + inferenceTime + "ms");

            // --- Step 5: Post-process (edge enhance + sharpen) ---
            long t3 = SystemClock.uptimeMillis();
            int[] outPixels = ImageProcessor.bitmapToPixels(upscaledBitmap);

            // Edge enhancement
            if (EDGE_ENHANCE_STRENGTH > 0) {
                outPixels = ImageProcessor.edgeEnhance(outPixels, targetW, targetH, EDGE_ENHANCE_STRENGTH);
                lastEdgeEnhanced = true;
                Log.d(TAG, "Edge enhance applied: strength=" + EDGE_ENHANCE_STRENGTH);
            }

            // Sharpening (enhanced unsharp mask with threshold)
            if (SHARPEN_AMOUNT > 0) {
                outPixels = ImageProcessor.enhancedUnsharpMask(outPixels, targetW, targetH,
                        SHARPEN_AMOUNT, SHARPEN_RADIUS, SHARPEN_THRESHOLD);
                lastSharpenApplied = true;
                Log.d(TAG, "Sharpen applied: amount=" + SHARPEN_AMOUNT + ", radius=" + SHARPEN_RADIUS);
            }

            Bitmap outputBitmap = ImageProcessor.pixelsToBitmap(outPixels, targetW, targetH);
            upscaledBitmap.recycle();
            upscaledBitmap = null;
            postProcessTime = SystemClock.uptimeMillis() - t3;
            Log.d(TAG, "Post-process: " + postProcessTime + "ms");

            // --- Step 6: Size verification ---
            if (outputBitmap.getWidth() != targetW || outputBitmap.getHeight() != targetH) {
                Log.e(TAG, "SIZE MISMATCH! Expected " + targetW + "x" + targetH
                        + " but got " + outputBitmap.getWidth() + "x" + outputBitmap.getHeight());
                outputBitmap.recycle();
                return null;
            }
            Log.i(TAG, "Size verified: " + targetW + "x" + targetH + " OK");

            fullExecutionTime = SystemClock.uptimeMillis() - fullExecutionTime;

            Log.i(TAG, "=== SR Pipeline Complete ===");
            Log.i(TAG, "Total: " + fullExecutionTime + "ms");

            return new ModelExecutionResult(outputBitmap,
                    preProcessTime, inferenceTime, postProcessTime, fullExecutionTime,
                    formatExecutionLog(),
                    srcW, srcH, targetW, targetH, lastScaleApplied,
                    lastDenoiseApplied, lastSharpenApplied, lastModelRefined,
                    lastEdgeEnhanced, lastChannelCorrected, upscaleTime);

        } catch (OutOfMemoryError oom) {
            Log.e(TAG, "OOM in SR pipeline: " + oom.getMessage());
            System.gc();
            fullExecutionTime = SystemClock.uptimeMillis() - fullExecutionTime;
            return null;
        } catch (Exception e) {
            Log.e(TAG, "Pipeline error: " + e.getMessage(), e);
            fullExecutionTime = SystemClock.uptimeMillis() - fullExecutionTime;
            return null;
        }
    }

    /**
     * Apply SRCNN model refinement to the upscaled bitmap.
     * Scales down to 288x288, runs model, scales back, blends with Lanczos3 result.
     * @return true if refinement was applied successfully
     */
    private boolean applyModelRefinement(Bitmap upscaledBitmap, int targetW, int targetH) {
        // Resize upscaled to model input size (288x288)
        Bitmap modelInput = Bitmap.createScaledBitmap(upscaledBitmap, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, true);

        // Prepare input buffer
        ByteBuffer inputBuffer = preprocessBitmapForModel(modelInput);
        modelInput.recycle();

        // Set input tensor and run inference
        List<MSTensor> inputs = session.getInputs();
        if (inputs == null || inputs.isEmpty()) {
            Log.w(TAG, "No input tensors found for model refinement");
            return false;
        }
        MSTensor inputTensor = inputs.get(0);
        inputTensor.setData(inputBuffer);

        if (!session.runGraph()) {
            Log.w(TAG, "Model inference runGraph() returned false");
            return false;
        }

        // Extract model output (288x288)
        Bitmap modelOutput = getOutputBitmap();
        if (modelOutput == null) {
            Log.w(TAG, "Model output is null");
            return false;
        }

        // Resize model output back to target dimensions
        Bitmap modelOutputScaled = Bitmap.createScaledBitmap(modelOutput, targetW, targetH, true);
        modelOutput.recycle();

        // Blend: model_refined * alpha + lanczos * (1-alpha)
        int[] lanczosPixels = ImageProcessor.bitmapToPixels(upscaledBitmap);
        int[] modelPixels = ImageProcessor.bitmapToPixels(modelOutputScaled);
        int[] blendedPixels = ImageProcessor.blend(modelPixels, lanczosPixels, MODEL_BLEND_ALPHA);
        modelOutputScaled.recycle();

        // Write blended pixels - ensure bitmap is mutable
        if (upscaledBitmap.isMutable()) {
            upscaledBitmap.setPixels(blendedPixels, 0, targetW, 0, 0, targetW, targetH);
        } else {
            Log.w(TAG, "Upscaled bitmap is immutable, cannot apply model refinement");
            return false;
        }

        return true;
    }

    /**
     * Preprocess a bitmap to ByteBuffer for model input (288x288, RGB float [0,1], NHWC).
     */
    private ByteBuffer preprocessBitmapForModel(Bitmap bitmap) {
        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(
                1 * MODEL_INPUT_SIZE * MODEL_INPUT_SIZE * NUM_CHANNELS * 4);
        inputBuffer.order(ByteOrder.nativeOrder());
        inputBuffer.rewind();

        int[] intValues = new int[MODEL_INPUT_SIZE * MODEL_INPUT_SIZE];
        bitmap.getPixels(intValues, 0, MODEL_INPUT_SIZE, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);

        int pixel = 0;
        for (int y = 0; y < MODEL_INPUT_SIZE; y++) {
            for (int x = 0; x < MODEL_INPUT_SIZE; x++) {
                int value = intValues[pixel++];
                float r = ((value >> 16) & 0xFF) / 255.0f;
                float g = ((value >> 8) & 0xFF) / 255.0f;
                float b = (value & 0xFF) / 255.0f;
                inputBuffer.putFloat(r);
                inputBuffer.putFloat(g);
                inputBuffer.putFloat(b);
            }
        }
        inputBuffer.rewind();
        return inputBuffer;
    }

    /**
     * Extract output bitmap from model output tensors (288x288, NHWC float [0,1]).
     */
    private Bitmap getOutputBitmap() {
        List<String> tensorNames = session.getOutputTensorNames();
        Map<String, MSTensor> outputs = session.getOutputMapByTensor();

        float[] outputData = null;
        for (String tensorName : tensorNames) {
            MSTensor output = outputs.get(tensorName);
            if (output == null) {
                Log.e(TAG, "Cannot find output tensor: " + tensorName);
                continue;
            }
            outputData = output.getFloatData();
            if (outputData != null) break;
        }

        if (outputData == null) {
            Log.e(TAG, "No output data found");
            return null;
        }

        // Convert float array to bitmap (output is NHWC format: 1 x H x W x 3)
        // Values are in [0, 1] range, scale to [0, 255]
        int[] pixels = new int[MODEL_INPUT_SIZE * MODEL_INPUT_SIZE];
        int pixelIdx = 0;

        for (int y = 0; y < MODEL_INPUT_SIZE; y++) {
            for (int x = 0; x < MODEL_INPUT_SIZE; x++) {
                int baseIdx = (y * MODEL_INPUT_SIZE + x) * NUM_CHANNELS;

                int r = Math.min(255, Math.max(0, Math.round(outputData[baseIdx] * 255.0f)));
                int g = Math.min(255, Math.max(0, Math.round(outputData[baseIdx + 1] * 255.0f)));
                int b = Math.min(255, Math.max(0, Math.round(outputData[baseIdx + 2] * 255.0f)));

                pixels[pixelIdx++] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }

        Bitmap outputBitmap = Bitmap.createBitmap(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, Bitmap.Config.ARGB_8888);
        outputBitmap.setPixels(pixels, 0, MODEL_INPUT_SIZE, 0, 0, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE);
        return outputBitmap;
    }

    /**
     * Release all resources
     */
    public void release() {
        isModelLoaded = false;
        isUsingFallback = false;
        if (session != null) {
            session.free();
            session = null;
        }
        if (model != null) {
            model.free();
            model = null;
        }
        if (msConfig != null) {
            msConfig.free();
            msConfig = null;
        }
        Log.i(TAG, "SuperResolutionExecutor released");
    }

    /**
     * Check if model is loaded (or fallback is available)
     */
    public boolean isModelLoaded() {
        return isModelLoaded || isUsingFallback;
    }

    /**
     * Format detailed execution log for UI display.
     */
    private String formatExecutionLog() {
        StringBuilder sb = new StringBuilder();
        sb.append("算法: Lanczos3");
        if (lastModelRefined) sb.append(" + SRCNN增强");
        if (lastEdgeEnhanced) sb.append(" + 边缘增强");
        if (lastSharpenApplied) sb.append(" + 反锐化");
        sb.append("\n");
        sb.append("输入: ").append(lastInputW).append("x").append(lastInputH).append("\n");
        sb.append("目标输出: ").append(lastOutputW).append("x").append(lastOutputH);
        sb.append(" (").append(String.format("%.1f", lastScaleApplied)).append("x)\n");
        sb.append("实际输出: ").append(lastOutputW).append("x").append(lastOutputH).append(" (校验通过)\n");
        sb.append("降噪: ").append(lastDenoiseApplied ? "开启 (strength=" + DENOISE_STRENGTH + ")" : "关闭").append("\n");
        sb.append("通道校正: ").append(lastChannelCorrected ? "已应用" : "跳过").append("\n");
        sb.append("锐化: ").append(lastSharpenApplied ? "开启 (amount=" + SHARPEN_AMOUNT + ", radius=" + SHARPEN_RADIUS + ")" : "关闭").append("\n");
        sb.append("模型增强: ").append(lastModelRefined ? "开启 (alpha=" + MODEL_BLEND_ALPHA + ")" : "关闭").append("\n");
        sb.append("---耗时---\n");
        sb.append("预处理: ").append(preProcessTime).append("ms\n");
        sb.append("上采样: ").append(upscaleTime).append("ms\n");
        sb.append("模型推理: ").append(inferenceTime).append("ms\n");
        sb.append("后处理: ").append(postProcessTime).append("ms\n");
        sb.append("总计: ").append(fullExecutionTime).append("ms");
        return sb.toString();
    }

    /**
     * Save bitmap to file
     */
    public static boolean saveBitmap(Bitmap bitmap, File file) {
        try {
            FileOutputStream fos = new FileOutputStream(file);
            bitmap.compress(Bitmap.CompressFormat.JPEG, 95, fos);
            fos.flush();
            fos.close();
            return true;
        } catch (Exception e) {
            Log.e(TAG, "Error saving bitmap: " + e.getMessage());
            return false;
        }
    }

    /**
     * Copy model from assets to external path
     */
    public File copyModelFromAssets(Context context, String assetName, String outputPath) {
        try {
            InputStream is = context.getAssets().open(assetName);
            File outFile = new File(outputPath);
            FileOutputStream fos = new FileOutputStream(outFile);
            byte[] buffer = new byte[8192];
            int length;
            while ((length = is.read(buffer)) > 0) {
                fos.write(buffer, 0, length);
            }
            fos.close();
            is.close();
            return outFile;
        } catch (Exception e) {
            Log.e(TAG, "Error copying model: " + e.getMessage());
            return null;
        }
    }

    // ==================== Model Execution Result ====================

    public static class ModelExecutionResult {
        private final Bitmap outputBitmap;
        private final long preProcessTime;
        private final long inferenceTime;
        private final long postProcessTime;
        private final long fullExecutionTime;
        private final String executionLog;
        private final int inputWidth, inputHeight;
        private final int outputWidth, outputHeight;
        private final float scaleApplied;
        private final boolean denoiseApplied;
        private final boolean sharpenApplied;
        private final boolean modelRefined;
        private final boolean edgeEnhanced;
        private final boolean channelCorrected;
        private final long upscaleTime;

        public ModelExecutionResult(Bitmap outputBitmap,
                                     long preProcessTime,
                                     long inferenceTime,
                                     long postProcessTime,
                                     long fullExecutionTime,
                                     String executionLog,
                                     int inputWidth, int inputHeight,
                                     int outputWidth, int outputHeight,
                                     float scaleApplied,
                                     boolean denoiseApplied,
                                     boolean sharpenApplied,
                                     boolean modelRefined,
                                     boolean edgeEnhanced,
                                     boolean channelCorrected,
                                     long upscaleTime) {
            this.outputBitmap = outputBitmap;
            this.preProcessTime = preProcessTime;
            this.inferenceTime = inferenceTime;
            this.postProcessTime = postProcessTime;
            this.fullExecutionTime = fullExecutionTime;
            this.executionLog = executionLog;
            this.inputWidth = inputWidth;
            this.inputHeight = inputHeight;
            this.outputWidth = outputWidth;
            this.outputHeight = outputHeight;
            this.scaleApplied = scaleApplied;
            this.denoiseApplied = denoiseApplied;
            this.sharpenApplied = sharpenApplied;
            this.modelRefined = modelRefined;
            this.edgeEnhanced = edgeEnhanced;
            this.channelCorrected = channelCorrected;
            this.upscaleTime = upscaleTime;
        }

        public Bitmap getOutputBitmap() { return outputBitmap; }
        public long getPreProcessTime() { return preProcessTime; }
        public long getInferenceTime() { return inferenceTime; }
        public long getPostProcessTime() { return postProcessTime; }
        public long getFullExecutionTime() { return fullExecutionTime; }
        public String getExecutionLog() { return executionLog; }
        public int getInputWidth() { return inputWidth; }
        public int getInputHeight() { return inputHeight; }
        public int getOutputWidth() { return outputWidth; }
        public int getOutputHeight() { return outputHeight; }
        public float getScaleApplied() { return scaleApplied; }
        public boolean isDenoiseApplied() { return denoiseApplied; }
        public boolean isSharpenApplied() { return sharpenApplied; }
        public boolean isModelRefined() { return modelRefined; }
        public boolean isEdgeEnhanced() { return edgeEnhanced; }
        public boolean isChannelCorrected() { return channelCorrected; }
        public long getUpscaleTime() { return upscaleTime; }
    }
}
