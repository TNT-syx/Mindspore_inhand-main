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
 * Takes a low-resolution input image and produces a higher-resolution output.
 * The model uses a scale factor of 3x (e.g., 96x96 → 288x288).
 */
public class SuperResolutionExecutor {
    private static final String TAG = "SuperResolutionExecutor";

    // Model input/output dimensions (adjust based on actual model)
    private static final int INPUT_SIZE = 96;       // Low-res input size
    private static final int SCALE_FACTOR = 3;      // 3x super resolution
    private static final int OUTPUT_SIZE = INPUT_SIZE * SCALE_FACTOR; // 288
    private static final int NUM_CHANNELS = 3;       // RGB

    private Context mContext;
    private MSConfig msConfig;
    private LiteSession session;
    private Model model;
    private boolean isModelLoaded = false;
    private boolean isUsingFallback = false;  // true when using bicubic fallback (no real model)

    private long fullExecutionTime;
    private long preProcessTime;
    private long inferenceTime;
    private long postProcessTime;

    private final int NUM_THREADS = 4;

    // Model path storage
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
     * Execute super resolution on input bitmap.
     * Uses real MindSpore model if available, otherwise falls back to bicubic interpolation.
     * @param inputBitmap low-resolution input image
     * @return ModelExecutionResult containing the high-resolution output bitmap
     */
    public ModelExecutionResult execute(Bitmap inputBitmap) {
        if (isUsingFallback) {
            return executeFallback(inputBitmap);
        }

        if (!isModelLoaded) {
            Log.e(TAG, "Model not loaded");
            return null;
        }

        fullExecutionTime = SystemClock.uptimeMillis();
        preProcessTime = SystemClock.uptimeMillis();

        try {
            // Preprocess: resize input and convert to YUV or RGB format
            ByteBuffer inputBuffer = preprocessImage(inputBitmap);
            preProcessTime = SystemClock.uptimeMillis() - preProcessTime;

            // Set input tensor
            List<MSTensor> inputs = session.getInputs();
            if (inputs == null || inputs.isEmpty()) {
                Log.e(TAG, "No input tensors found");
                return null;
            }
            MSTensor inputTensor = inputs.get(0);
            inputTensor.setData(inputBuffer);

            // Run inference
            inferenceTime = SystemClock.uptimeMillis();
            if (!session.runGraph()) {
                Log.e(TAG, "Run graph failed");
                return null;
            }
            inferenceTime = SystemClock.uptimeMillis() - inferenceTime;

            // Get output
            postProcessTime = SystemClock.uptimeMillis();
            Bitmap outputBitmap = getOutputBitmap();
            postProcessTime = SystemClock.uptimeMillis() - postProcessTime;

            fullExecutionTime = SystemClock.uptimeMillis() - fullExecutionTime;

            Log.d(TAG, "Inference completed:");
            Log.d(TAG, "  Pre-process: " + preProcessTime + "ms");
            Log.d(TAG, "  Inference: " + inferenceTime + "ms");
            Log.d(TAG, "  Post-process: " + postProcessTime + "ms");
            Log.d(TAG, "  Total: " + fullExecutionTime + "ms");

            return new ModelExecutionResult(outputBitmap,
                    preProcessTime, inferenceTime, postProcessTime, fullExecutionTime,
                    formatExecutionLog());

        } catch (Exception e) {
            Log.e(TAG, "Error during inference: " + e.getMessage(), e);
            return null;
        }
    }

    /**
     * Preprocess input image to ByteBuffer
     * Converts to RGB float format [0, 1], resized to INPUT_SIZE x INPUT_SIZE
     */
    private ByteBuffer preprocessImage(Bitmap bitmap) {
        Bitmap resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);

        ByteBuffer inputBuffer = ByteBuffer.allocateDirect(
                1 * INPUT_SIZE * INPUT_SIZE * NUM_CHANNELS * 4); // float32
        inputBuffer.order(ByteOrder.nativeOrder());
        inputBuffer.rewind();

        int[] intValues = new int[INPUT_SIZE * INPUT_SIZE];
        resizedBitmap.getPixels(intValues, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);

        int pixel = 0;
        for (int y = 0; y < INPUT_SIZE; y++) {
            for (int x = 0; x < INPUT_SIZE; x++) {
                int value = intValues[pixel++];
                // Normalize to [0, 1]
                float r = ((value >> 16) & 0xFF) / 255.0f;
                float g = ((value >> 8) & 0xFF) / 255.0f;
                float b = (value & 0xFF) / 255.0f;
                inputBuffer.putFloat(r);
                inputBuffer.putFloat(g);
                inputBuffer.putFloat(b);
            }
        }

        inputBuffer.rewind();
        if (!resizedBitmap.isRecycled() && resizedBitmap != bitmap) {
            resizedBitmap.recycle();
        }
        return inputBuffer;
    }

    /**
     * Extract output bitmap from model output tensors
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
        int[] pixels = new int[OUTPUT_SIZE * OUTPUT_SIZE];
        int pixelIdx = 0;

        for (int y = 0; y < OUTPUT_SIZE; y++) {
            for (int x = 0; x < OUTPUT_SIZE; x++) {
                int baseIdx = (y * OUTPUT_SIZE + x) * NUM_CHANNELS;

                int r = Math.min(255, Math.max(0, Math.round(outputData[baseIdx] * 255.0f)));
                int g = Math.min(255, Math.max(0, Math.round(outputData[baseIdx + 1] * 255.0f)));
                int b = Math.min(255, Math.max(0, Math.round(outputData[baseIdx + 2] * 255.0f)));

                pixels[pixelIdx++] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }

        Bitmap outputBitmap = Bitmap.createBitmap(OUTPUT_SIZE, OUTPUT_SIZE, Bitmap.Config.ARGB_8888);
        outputBitmap.setPixels(pixels, 0, OUTPUT_SIZE, 0, 0, OUTPUT_SIZE, OUTPUT_SIZE);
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
     * Super-resolution using Lanczos3 interpolation + unsharp mask.
     * Based on OpenCV dnn_superres concepts.
     * Reference: https://blog.csdn.net/LuohenYJ/article/details/108207700
     */
    private ModelExecutionResult executeFallback(Bitmap inputBitmap) {
        fullExecutionTime = SystemClock.uptimeMillis();

        int srcWidth = inputBitmap.getWidth();
        int srcHeight = inputBitmap.getHeight();
        int outWidth = srcWidth * SCALE_FACTOR;
        int outHeight = srcHeight * SCALE_FACTOR;

        // Cap output dimensions to avoid OOM and excessive processing time
        int maxDim = 2048;
        int effectiveScale = SCALE_FACTOR;
        if (outWidth > maxDim || outHeight > maxDim) {
            float capScale = Math.min((float) maxDim / outWidth, (float) maxDim / outHeight);
            outWidth = (int) (outWidth * capScale);
            outHeight = (int) (outHeight * capScale);
            effectiveScale = Math.max(1, Math.round((float) outWidth / srcWidth));
        }

        preProcessTime = 0;

        inferenceTime = SystemClock.uptimeMillis();
        // Use Lanczos3 interpolation (better than bicubic) with unsharp mask sharpening
        Bitmap outputBitmap = LanczosUpscaler.upscale(inputBitmap, effectiveScale, true);
        inferenceTime = SystemClock.uptimeMillis() - inferenceTime;

        postProcessTime = 0;
        fullExecutionTime = SystemClock.uptimeMillis() - fullExecutionTime;

        Log.d(TAG, "SR completed (Lanczos3 + unsharp mask):");
        Log.d(TAG, "  Original: " + srcWidth + "×" + srcHeight);
        Log.d(TAG, "  Output: " + outWidth + "×" + outHeight);
        Log.d(TAG, "  Processing: " + inferenceTime + "ms");
        Log.d(TAG, "  Total: " + fullExecutionTime + "ms");

        return new ModelExecutionResult(outputBitmap,
                preProcessTime, inferenceTime, postProcessTime, fullExecutionTime,
                formatFallbackLog(srcWidth, srcHeight, outWidth, outHeight, effectiveScale));
    }

    private String formatFallbackLog(int srcW, int srcH, int outW, int outH, int scale) {
        return "算法: Lanczos3 插值 + 反锐化掩模\n输入: " + srcW + "×" + srcH +
                "\n输出: " + outW + "×" + outH + " (" + scale + "× 放大)" +
                "\n\n处理耗时: " + inferenceTime + " ms" +
                "\n总计: " + fullExecutionTime + " ms" +
                "\n\n💡 提示：放入真实 .ms 模型文件\n即可使用 AI 超分辨率推理";
    }

    /**
     * Check if model is loaded (or fallback is available)
     */
    public boolean isModelLoaded() {
        return isModelLoaded || isUsingFallback;
    }

    /**
     * Format execution log for display
     */
    private String formatExecutionLog() {
        return "Input Size: " + INPUT_SIZE + "×" + INPUT_SIZE +
                "\nOutput Size: " + OUTPUT_SIZE + "×" + OUTPUT_SIZE +
                " (" + SCALE_FACTOR + "× upscale)" +
                "\n\nPre-process: " + preProcessTime + " ms" +
                "\nInference: " + inferenceTime + " ms" +
                "\nPost-process: " + postProcessTime + " ms" +
                "\nTotal: " + fullExecutionTime + " ms";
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

        public ModelExecutionResult(Bitmap outputBitmap,
                                     long preProcessTime,
                                     long inferenceTime,
                                     long postProcessTime,
                                     long fullExecutionTime,
                                     String executionLog) {
            this.outputBitmap = outputBitmap;
            this.preProcessTime = preProcessTime;
            this.inferenceTime = inferenceTime;
            this.postProcessTime = postProcessTime;
            this.fullExecutionTime = fullExecutionTime;
            this.executionLog = executionLog;
        }

        public Bitmap getOutputBitmap() { return outputBitmap; }
        public long getPreProcessTime() { return preProcessTime; }
        public long getInferenceTime() { return inferenceTime; }
        public long getPostProcessTime() { return postProcessTime; }
        public long getFullExecutionTime() { return fullExecutionTime; }
        public String getExecutionLog() { return executionLog; }
    }
}
