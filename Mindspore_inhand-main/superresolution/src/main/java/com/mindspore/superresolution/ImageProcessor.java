/**
 * Image processing utilities for super-resolution pipeline.
 * Provides denoising, sharpening, edge enhancement, and channel alignment correction.
 */
package com.mindspore.superresolution;

import android.graphics.Bitmap;
import android.util.Log;

public class ImageProcessor {
    private static final String TAG = "ImageProcessor";

    // ==================== 1. Fast Denoise (3x3 Median Filter) ====================

    /**
     * Fast 3x3 median filter denoising.
     * Removes salt-and-pepper noise and small artifacts before upscaling.
     *
     * @param pixels   ARGB pixel array
     * @param w        Image width
     * @param h        Image height
     * @param strength Denoise strength (1=light, 2=medium, 3=strong)
     * @return Denoised pixel array
     */
    public static int[] fastDenoise(int[] pixels, int w, int h, int strength) {
        if (strength < 1) return pixels;

        int radius = Math.min(strength, 2); // cap at 2 for performance
        int maxCount = (2 * radius + 1) * (2 * radius + 1); // up to 25 for radius=2
        int[] result = new int[w * h];

        int[] rBuf = new int[maxCount];
        int[] gBuf = new int[maxCount];
        int[] bBuf = new int[maxCount];

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int count = 0;
                for (int ky = -radius; ky <= radius; ky++) {
                    for (int kx = -radius; kx <= radius; kx++) {
                        int sy = y + ky;
                        int sx = x + kx;
                        if (sy >= 0 && sy < h && sx >= 0 && sx < w) {
                            int p = pixels[sy * w + sx];
                            rBuf[count] = (p >> 16) & 0xFF;
                            gBuf[count] = (p >> 8) & 0xFF;
                            bBuf[count] = p & 0xFF;
                            count++;
                        }
                    }
                }
                // Median via partial sort (select middle element)
                int r = median(rBuf, count);
                int g = median(gBuf, count);
                int b = median(bBuf, count);
                result[y * w + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        return result;
    }

    /**
     * Find median of first 'count' elements using simple insertion sort.
     */
    private static int median(int[] arr, int count) {
        // Sort only the first 'count' elements
        for (int i = 1; i < count; i++) {
            int key = arr[i];
            int j = i - 1;
            while (j >= 0 && arr[j] > key) {
                arr[j + 1] = arr[j];
                j--;
            }
            arr[j + 1] = key;
        }
        return arr[count / 2];
    }

    // ==================== 2. Enhanced Unsharp Mask ====================

    /**
     * Enhanced unsharp mask with threshold control.
     * result = original + amount * (original - blurred) only where |original - blurred| > threshold
     *
     * @param pixels    ARGB pixel array
     * @param w         Image width
     * @param h         Image height
     * @param amount    Sharpening strength (0.5-2.0)
     * @param radius    Blur radius for creating the mask
     * @param threshold Minimum edge difference to apply sharpening (0-50)
     * @return Sharpened pixel array
     */
    public static int[] enhancedUnsharpMask(int[] pixels, int w, int h,
                                             float amount, float radius, float threshold) {
        int[] blurred = gaussianBlur(pixels, w, h, (int) Math.ceil(radius));
        int[] result = new int[w * h];

        for (int i = 0; i < pixels.length; i++) {
            int orig = pixels[i];
            int blur = blurred[i];

            int origR = (orig >> 16) & 0xFF;
            int origG = (orig >> 8) & 0xFF;
            int origB = orig & 0xFF;
            int blurR = (blur >> 16) & 0xFF;
            int blurG = (blur >> 8) & 0xFF;
            int blurB = blur & 0xFF;

            // Compute difference magnitude
            int diffR = origR - blurR;
            int diffG = origG - blurG;
            int diffB = origB - blurB;
            float magnitude = (float) Math.sqrt(diffR * diffR + diffG * diffG + diffB * diffB);

            // Only sharpen where edge strength exceeds threshold
            if (magnitude > threshold) {
                float factor = amount * Math.min(1.0f, magnitude / 100.0f);
                int r = clamp(origR + (int) (factor * diffR));
                int g = clamp(origG + (int) (factor * diffG));
                int b = clamp(origB + (int) (factor * diffB));
                result[i] = (orig & 0xFF000000) | (r << 16) | (g << 8) | b;
            } else {
                result[i] = orig;
            }
        }
        return result;
    }

    // ==================== 3. Edge Enhancement (Laplacian) ====================

    /**
     * Laplacian edge enhancement.
     * Enhances edges without amplifying flat regions, targeting hair/fine detail.
     *
     * @param pixels   ARGB pixel array
     * @param w        Image width
     * @param h        Image height
     * @param strength Enhancement strength (0.1-1.0)
     * @return Edge-enhanced pixel array
     */
    public static int[] edgeEnhance(int[] pixels, int w, int h, float strength) {
        int[] result = new int[w * h];

        // Laplacian kernel: [0,-1,0; -1,4,-1; 0,-1,0] (cross pattern)
        for (int y = 1; y < h - 1; y++) {
            for (int x = 1; x < w - 1; x++) {
                int idx = y * w + x;
                int center = pixels[idx];
                int top = pixels[(y - 1) * w + x];
                int bottom = pixels[(y + 1) * w + x];
                int left = pixels[y * w + (x - 1)];
                int right = pixels[y * w + (x + 1)];

                int cR = (center >> 16) & 0xFF, cG = (center >> 8) & 0xFF, cB = center & 0xFF;
                int tR = (top >> 16) & 0xFF, tG = (top >> 8) & 0xFF, tB = top & 0xFF;
                int bR = (bottom >> 16) & 0xFF, bG = (bottom >> 8) & 0xFF, bB = bottom & 0xFF;
                int lR = (left >> 16) & 0xFF, lG = (left >> 8) & 0xFF, lB = left & 0xFF;
                int rR = (right >> 16) & 0xFF, rG = (right >> 8) & 0xFF, rB = right & 0xFF;

                // Laplacian: 4*center - (top + bottom + left + right)
                int lapR = 4 * cR - tR - bR - lR - rR;
                int lapG = 4 * cG - tG - bG - lG - rG;
                int lapB = 4 * cB - tB - bB - lB - rB;

                // Add edge detail back with controlled strength
                int newR = clamp(cR + (int) (strength * lapR));
                int newG = clamp(cG + (int) (strength * lapG));
                int newB = clamp(cB + (int) (strength * lapB));

                result[idx] = (center & 0xFF000000) | (newR << 16) | (newG << 8) | newB;
            }
        }

        // Copy border pixels
        for (int x = 0; x < w; x++) {
            result[x] = pixels[x];
            result[(h - 1) * w + x] = pixels[(h - 1) * w + x];
        }
        for (int y = 0; y < h; y++) {
            result[y * w] = pixels[y * w];
            result[y * w + (w - 1)] = pixels[y * w + (w - 1)];
        }

        return result;
    }

    // ==================== 4. Channel Alignment Correction ====================

    /**
     * Detect and correct RGB channel sub-pixel misalignment.
     * Fixes color fringing (red/blue/green edges) caused by channel offset.
     * Uses cross-correlation to detect shift, then realigns channels.
     *
     * @param pixels ARGB pixel array
     * @param w      Image width
     * @param h      Image height
     * @return Channel-aligned pixel array
     */
    public static int[] correctChannelAlignment(int[] pixels, int w, int h) {
        // Detect channel offset using edge correlation on a sample region
        int sampleW = Math.min(w, 128);
        int sampleH = Math.min(h, 128);
        int startX = (w - sampleW) / 2;
        int startY = (h - sampleH) / 2;

        // Compute average R-B and R-G horizontal gradients in sample
        double avgRBShift = 0, avgRGShift = 0;
        int sampleCount = 0;

        for (int y = startY + 2; y < startY + sampleH - 2; y += 4) {
            for (int x = startX + 2; x < startX + sampleW - 2; x += 4) {
                int idx = y * w + x;
                int c = pixels[idx];
                int r = (c >> 16) & 0xFF;
                int g = (c >> 8) & 0xFF;
                int b = c & 0xFF;

                // Right neighbor
                int rIdx = y * w + (x + 1);
                int rc = pixels[rIdx];
                int rr = (rc >> 16) & 0xFF;
                int rg = (rc >> 8) & 0xFF;
                int rb = rc & 0xFF;

                // Left neighbor
                int lIdx = y * w + (x - 1);
                int lc = pixels[lIdx];
                int lr = (lc >> 16) & 0xFF;
                int lg = (lc >> 8) & 0xFF;
                int lb = lc & 0xFF;

                // Detect if shifting B toward R reduces difference
                double gradR = Math.abs(rr - lr);
                double gradB = Math.abs(rb - lb);

                if (gradR > 10 && gradB > 10) { // Only on strong edges
                    // Check if B is shifted relative to R
                    int rightB = (pixels[y * w + (x + 1)] & 0xFF);
                    int leftB = (pixels[y * w + (x - 1)] & 0xFF);
                    if (Math.abs(r - rightB) < Math.abs(r - b)) {
                        avgRBShift += 1.0; // B seems shifted right
                    } else if (Math.abs(r - leftB) < Math.abs(r - b)) {
                        avgRBShift -= 1.0; // B seems shifted left
                    }
                    sampleCount++;
                }
            }
        }

        // If detected shift is significant (>= 0.5 pixel average), apply correction
        if (sampleCount > 0) {
            double detectedShift = avgRBShift / sampleCount;
            Log.d(TAG, "Channel alignment: detected R-B shift = " + String.format("%.2f", detectedShift)
                    + " from " + sampleCount + " edge samples");

            if (Math.abs(detectedShift) >= 0.3) {
                // Apply sub-pixel correction by blending channels with neighbors
                int shiftDir = detectedShift > 0 ? 1 : -1;
                int[] corrected = new int[w * h];

                for (int y = 0; y < h; y++) {
                    for (int x = 0; x < w; x++) {
                        int idx = y * w + x;
                        int c = pixels[idx];
                        int r = (c >> 16) & 0xFF;
                        int g = (c >> 8) & 0xFF;
                        int b = c & 0xFF;

                        // Shift B channel by 1 pixel in opposite direction
                        int bx = x - shiftDir;
                        if (bx >= 0 && bx < w) {
                            int neighborB = pixels[y * w + bx] & 0xFF;
                            // Blend 70% original B + 30% shifted B
                            b = (int) (0.7f * b + 0.3f * neighborB);
                            b = clamp(b);
                        }

                        corrected[idx] = (c & 0xFF000000) | (r << 16) | (g << 8) | b;
                    }
                }
                Log.i(TAG, "Channel alignment correction applied (shift=" + shiftDir + ")");
                return corrected;
            }
        }

        Log.d(TAG, "Channel alignment: no significant offset detected, skipping correction");
        return pixels;
    }

    // ==================== 5. Blend two images ====================

    /**
     * Alpha-blend two pixel arrays: result = a * alpha + b * (1 - alpha)
     */
    public static int[] blend(int[] a, int[] b, float alpha) {
        int[] result = new int[a.length];
        float beta = 1.0f - alpha;
        for (int i = 0; i < a.length; i++) {
            int pa = a[i], pb = b[i];
            int r = clamp((int) (((pa >> 16) & 0xFF) * alpha + ((pb >> 16) & 0xFF) * beta));
            int g = clamp((int) (((pa >> 8) & 0xFF) * alpha + ((pb >> 8) & 0xFF) * beta));
            int bl = clamp((int) ((pa & 0xFF) * alpha + (pb & 0xFF) * beta));
            result[i] = 0xFF000000 | (r << 16) | (g << 8) | bl;
        }
        return result;
    }

    // ==================== Internal Helpers ====================

    /**
     * Gaussian blur approximation using 3-pass box blur (separable).
     */
    private static int[] gaussianBlur(int[] pixels, int w, int h, int radius) {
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
                temp[rowStart + x] = 0xFF000000 | ((rSum / count) << 16) | ((gSum / count) << 8) | (bSum / count);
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
                result[y * w + x] = 0xFF000000 | ((rSum / count) << 16) | ((gSum / count) << 8) | (bSum / count);
            }
        }
        return result;
    }

    /**
     * Extract pixels from Bitmap to int array (ARGB).
     */
    public static int[] bitmapToPixels(Bitmap bitmap) {
        int w = bitmap.getWidth();
        int h = bitmap.getHeight();
        int[] pixels = new int[w * h];
        bitmap.getPixels(pixels, 0, w, 0, 0, w, h);
        return pixels;
    }

    /**
     * Create Bitmap from int array (ARGB).
     */
    public static Bitmap pixelsToBitmap(int[] pixels, int w, int h) {
        Bitmap bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        bitmap.setPixels(pixels, 0, w, 0, 0, w, h);
        return bitmap;
    }

    private static int clamp(int v) {
        return Math.max(0, Math.min(255, v));
    }
}
