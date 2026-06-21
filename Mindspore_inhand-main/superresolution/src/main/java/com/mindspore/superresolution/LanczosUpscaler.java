/**
 * Pure Java Lanczos3 interpolation + unsharp mask sharpening.
 * Provides high-quality image upscaling without external model files.
 *
 * Based on the super-resolution concepts from OpenCV dnn_superres module:
 *   - Lanczos kernel preserves more high-frequency detail than bicubic
 *   - Unsharp mask enhances edge sharpness post-upscale
 *
 * Reference: https://blog.csdn.net/LuohenYJ/article/details/108207700
 */
package com.mindspore.superresolution;

import android.graphics.Bitmap;
import android.graphics.Color;
import android.util.Log;

public class LanczosUpscaler {
    private static final String TAG = "LanczosUpscaler";

    // Lanczos kernel radius (3 = Lanczos3)
    private static final int A = 3;

    /**
     * Upscale bitmap by given scale factor using Lanczos3 interpolation,
     * followed by unsharp mask sharpening.
     *
     * @param source    Input bitmap
     * @param scale     Upscale factor (2, 3, or 4)
     * @param sharpen   Apply unsharp mask after upscaling
     * @return Upscaled bitmap
     */
    public static Bitmap upscale(Bitmap source, int scale, boolean sharpen) {
        int srcW = source.getWidth();
        int srcH = source.getHeight();
        int dstW = srcW * scale;
        int dstH = srcH * scale;
        return upscaleToSize(source, dstW, dstH, sharpen);
    }

    /**
     * Upscale bitmap to exact target dimensions using Lanczos3 interpolation,
     * followed by optional unsharp mask sharpening.
     *
     * @param source  Input bitmap
     * @param dstW    Target width
     * @param dstH    Target height
     * @return Upscaled bitmap
     */
    public static Bitmap upscaleToSize(Bitmap source, int dstW, int dstH) {
        return upscaleToSize(source, dstW, dstH, true);
    }

    /**
     * Upscale bitmap to exact target dimensions using Lanczos3 interpolation,
     * followed by optional unsharp mask sharpening.
     *
     * @param source  Input bitmap
     * @param dstW    Target width
     * @param dstH    Target height
     * @param sharpen Apply unsharp mask after upscaling
     * @return Upscaled bitmap
     */
    public static Bitmap upscaleToSize(Bitmap source, int dstW, int dstH, boolean sharpen) {
        int srcW = source.getWidth();
        int srcH = source.getHeight();

        // Extract pixels from source
        int[] srcPixels = new int[srcW * srcH];
        source.getPixels(srcPixels, 0, srcW, 0, 0, srcW, srcH);

        // Lanczos3 upscale
        int[] dstPixels = lanczos3Upscale(srcPixels, srcW, srcH, dstW, dstH);

        // Apply unsharp mask if requested
        if (sharpen) {
            dstPixels = unsharpMask(dstPixels, dstW, dstH, 1.2f, 1.0f);
        }

        Bitmap result = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888);
        result.setPixels(dstPixels, 0, dstW, 0, 0, dstW, dstH);
        return result;
    }

    // ==================== Lanczos3 Interpolation ====================

    /**
     * Lanczos kernel function.
     * L(x) = sinc(x) * sinc(x/a)  for |x| < a, 0 otherwise
     */
    private static double lanczosKernel(double x) {
        if (x == 0.0) return 1.0;
        if (Math.abs(x) >= A) return 0.0;
        double pix = Math.PI * x;
        return (A * Math.sin(pix) * Math.sin(pix / A)) / (pix * pix);
    }

    /**
     * Lanczos3 interpolation upscaling.
     * For each output pixel, samples an A×A window from the input.
     */
    private static int[] lanczos3Upscale(int[] src, int srcW, int srcH, int dstW, int dstH) {
        int[] dst = new int[dstW * dstH];

        double xRatio = (double) srcW / dstW;
        double yRatio = (double) srcH / dstH;

        // Precompute kernel weights for sub-pixel positions
        // We need to sample up to 2*A positions per dimension

        for (int dy = 0; dy < dstH; dy++) {
            // Source y center
            double srcY = (dy + 0.5) * yRatio - 0.5;

            for (int dx = 0; dx < dstW; dx++) {
                double srcX = (dx + 0.5) * xRatio - 0.5;

                double sumR = 0, sumG = 0, sumB = 0;
                double weightSum = 0;

                // Sample A×A window
                int iMin = Math.max(0, (int) Math.floor(srcY) - A + 1);
                int iMax = Math.min(srcH - 1, (int) Math.floor(srcY) + A);
                int jMin = Math.max(0, (int) Math.floor(srcX) - A + 1);
                int jMax = Math.min(srcW - 1, (int) Math.floor(srcX) + A);

                for (int i = iMin; i <= iMax; i++) {
                    double wy = lanczosKernel(srcY - i);
                    if (wy == 0) continue;

                    for (int j = jMin; j <= jMax; j++) {
                        double wx = lanczosKernel(srcX - j);
                        if (wx == 0) continue;

                        double weight = wy * wx;
                        int pixel = src[i * srcW + j];

                        sumR += weight * ((pixel >> 16) & 0xFF);
                        sumG += weight * ((pixel >> 8) & 0xFF);
                        sumB += weight * (pixel & 0xFF);
                        weightSum += weight;
                    }
                }

                // Normalize and clamp
                int r = clamp((int) Math.round(sumR / weightSum));
                int g = clamp((int) Math.round(sumG / weightSum));
                int b = clamp((int) Math.round(sumB / weightSum));

                dst[dy * dstW + dx] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }

        return dst;
    }

    // ==================== Unsharp Mask ====================

    /**
     * Unsharp mask sharpening.
     * result = original + amount * (original - blurred)
     *
     * @param pixels  Image pixel array
     * @param w       Image width
     * @param h       Image height
     * @param amount  Sharpening strength (1.0-2.0, higher = sharper)
     * @param radius  Gaussian blur radius
     */
    private static int[] unsharpMask(int[] pixels, int w, int h, float amount, float radius) {
        // Create blurred version using fast box blur (3 passes approximates Gaussian)
        int[] blurred = boxBlur(pixels, w, h, (int) Math.ceil(radius));

        int[] result = new int[w * h];
        for (int i = 0; i < pixels.length; i++) {
            int orig = pixels[i];
            int blur = blurred[i];

            int r = clamp((int) (((orig >> 16) & 0xFF) + amount * (((orig >> 16) & 0xFF) - ((blur >> 16) & 0xFF))));
            int g = clamp((int) (((orig >> 8) & 0xFF) + amount * (((orig >> 8) & 0xFF) - ((blur >> 8) & 0xFF))));
            int b = clamp((int) ((orig & 0xFF) + amount * ((orig & 0xFF) - (blur & 0xFF))));

            result[i] = (orig & 0xFF000000) | (r << 16) | (g << 8) | b;
        }
        return result;
    }

    /**
     * Fast separable box blur (3 passes for Gaussian approximation).
     */
    private static int[] boxBlur(int[] pixels, int w, int h, int radius) {
        if (radius < 1) radius = 1;

        int[] temp = new int[w * h];

        // Horizontal pass
        for (int y = 0; y < h; y++) {
            int rowStart = y * w;
            for (int x = 0; x < w; x++) {
                int rSum = 0, gSum = 0, bSum = 0, count = 0;
                for (int kx = -radius; kx <= radius; kx++) {
                    int sx = x + kx;
                    if (sx >= 0 && sx < w) {
                        int p = pixels[rowStart + sx];
                        rSum += (p >> 16) & 0xFF;
                        gSum += (p >> 8) & 0xFF;
                        bSum += p & 0xFF;
                        count++;
                    }
                }
                int r = rSum / count, g = gSum / count, b = bSum / count;
                temp[rowStart + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }

        // Vertical pass
        int[] result = new int[w * h];
        for (int x = 0; x < w; x++) {
            for (int y = 0; y < h; y++) {
                int rSum = 0, gSum = 0, bSum = 0, count = 0;
                for (int ky = -radius; ky <= radius; ky++) {
                    int sy = y + ky;
                    if (sy >= 0 && sy < h) {
                        int p = temp[sy * w + x];
                        rSum += (p >> 16) & 0xFF;
                        gSum += (p >> 8) & 0xFF;
                        bSum += p & 0xFF;
                        count++;
                    }
                }
                int r = rSum / count, g = gSum / count, b = bSum / count;
                result[y * w + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }

        return result;
    }

    // ==================== Utility ====================

    private static int clamp(int v) {
        return Math.max(0, Math.min(255, v));
    }
}
