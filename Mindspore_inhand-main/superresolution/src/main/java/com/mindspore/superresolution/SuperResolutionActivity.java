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

import android.content.Intent;
import android.content.res.Configuration;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Log;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;
import androidx.core.content.FileProvider;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.alibaba.android.arouter.launcher.ARouter;
import com.bumptech.glide.Glide;
import com.mindspore.common.utils.Utils;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;

/**
 * Super Resolution Activity
 * Allows users to select a low-resolution image and upscale it using
 * a MindSpore Lite-based super resolution model.
 *
 * Features:
 * - Select image from gallery or camera
 * - Before/after preview
 * - Save upscaled image
 * - Custom model loading support
 * - Performance metrics display
 */
@Route(path = "/superresolution/SuperResolutionActivity")
public class SuperResolutionActivity extends AppCompatActivity {
    private static final String TAG = "SuperResolutionActivity";

    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_CHOOSE_CAMERA = 2;
    private static final int RC_PICK_MODEL = 3;

    private SuperResolutionExecutor modelExecutor;
    private boolean isRunningModel = false;
    private boolean isInitialized = false;

    // UI components
    private ImageView imgInput;           // Shows low-res input
    private ImageView imgOutput;          // Shows high-res output
    private TextView tvInputPlaceholder;
    private TextView tvOutputPlaceholder;
    private TextView tvOutputInfo;        // Performance info
    private ProgressBar progressBar;
    private Button btnExecute;
    private Button btnSave;

    private Uri imageUri;
    private Bitmap inputBitmap;
    private Bitmap outputBitmap;
    private NoticeDialog noticeDialog;
    private Integer maxWidthOfImage;
    private Integer maxHeightOfImage;
    private boolean isLandScape;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        ARouter.getInstance().inject(this);
        setContentView(R.layout.activity_super_resolution);
        this.isLandScape = getResources().getConfiguration().orientation == Configuration.ORIENTATION_LANDSCAPE;
        init();
    }

    private void init() {
        // Toolbar
        Toolbar mToolbar = findViewById(R.id.sr_toolbar);
        mToolbar.setTitle(getString(R.string.sr_title));
        setSupportActionBar(mToolbar);
        mToolbar.setNavigationOnClickListener(view -> finish());

        // UI components
        imgInput = findViewById(R.id.img_input);
        imgOutput = findViewById(R.id.img_output);
        tvInputPlaceholder = findViewById(R.id.tv_input_placeholder);
        tvOutputPlaceholder = findViewById(R.id.tv_output_placeholder);
        tvOutputInfo = findViewById(R.id.tv_output_info);
        progressBar = findViewById(R.id.progress);
        btnExecute = findViewById(R.id.btn_execute);
        btnSave = findViewById(R.id.btn_save);

        // Initialize model executor
        modelExecutor = new SuperResolutionExecutor(this);
        initModel();

        // Tap output image to view full-size with zoom
        imgOutput.setOnClickListener(v -> {
            if (outputBitmap != null && !outputBitmap.isRecycled()) {
                showFullScreenPreview(outputBitmap);
            }
        });
    }

    /**
     * Initialize model in background thread
     */
    private void initModel() {
        progressBar.setVisibility(View.VISIBLE);
        new Thread(() -> {
            boolean success = modelExecutor.init();
            runOnUiThread(() -> {
                progressBar.setVisibility(View.INVISIBLE);
                isInitialized = success;
                if (!success) {
                    Toast.makeText(this, R.string.sr_model_load_fail, Toast.LENGTH_LONG).show();
                    Log.e(TAG, "Model initialization failed.");
                } else if (modelExecutor.isUsingFallback()) {
                    // Fallback mode: show info toast
                    Toast.makeText(this, R.string.sr_fallback_mode, Toast.LENGTH_LONG).show();
                    Log.i(TAG, "Model initialized in fallback (bicubic) mode");
                } else {
                    Log.i(TAG, "Model initialized successfully");
                }
                updateExecuteButton();
            });
        }).start();
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_sr, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        int itemId = item.getItemId();
        if (itemId == R.id.item_help) {
            showHelpDialog();
        } else if (itemId == R.id.item_load_model) {
            openModelPicker();
        } else if (itemId == R.id.item_more) {
            Utils.openBrowser(this, "https://www.mindspore.cn");
        }
        return super.onOptionsItemSelected(item);
    }

    private void showHelpDialog() {
        noticeDialog = new NoticeDialog(this);
        noticeDialog.setTitleString(getString(R.string.sr_help_title));
        noticeDialog.setContentString(getString(R.string.sr_help_content));
        noticeDialog.setYesOnclickListener(() -> noticeDialog.dismiss());
        noticeDialog.show();
    }

    // ==================== Button Handlers ====================

    public void onClickSelectPhoto(View view) {
        openGallery();
    }

    public void onClickTakePhoto(View view) {
        openCamera();
    }

    public void onClickExecute(View view) {
        runSuperResolution();
    }

    public void onClickSave(View view) {
        saveOutputImage();
    }

    public void onClickSwap(View view) {
        if (outputBitmap != null) {
            // Use output as new input for iterative upscaling demo
            inputBitmap = outputBitmap;
            Glide.with(this).load(inputBitmap).into(imgInput);
            tvInputPlaceholder.setVisibility(View.GONE);
            outputBitmap = null;
            imgOutput.setImageDrawable(null);
            tvOutputPlaceholder.setVisibility(View.VISIBLE);
            tvOutputInfo.setVisibility(View.GONE);
            btnSave.setVisibility(View.GONE);
            updateExecuteButton();
        }
    }

    // ==================== Image Selection ====================

    private void openGallery() {
        Intent intent = new Intent(Intent.ACTION_PICK, null);
        intent.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intent, RC_CHOOSE_PHOTO);
    }

    private void openCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        File photoDir = getExternalFilesDir(Environment.DIRECTORY_PICTURES);
        if (photoDir != null && !photoDir.exists()) {
            photoDir.mkdirs();
        }
        String photoPath = new File(photoDir, "sr_photo.jpeg").getAbsolutePath();
        imageUri = FileProvider.getUriForFile(this,
                getApplicationContext().getPackageName() + ".fileprovider",
                new File(photoPath));
        intent.putExtra(MediaStore.EXTRA_OUTPUT, imageUri);
        startActivityForResult(intent, RC_CHOOSE_CAMERA);
    }

    private void openModelPicker() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        startActivityForResult(intent, RC_PICK_MODEL);
    }

    // ==================== Super Resolution Execution ====================

    private void runSuperResolution() {
        if (inputBitmap == null) {
            Toast.makeText(this, R.string.sr_select_image_first, Toast.LENGTH_SHORT).show();
            return;
        }

        if (!isInitialized) {
            Toast.makeText(this, R.string.sr_model_not_ready, Toast.LENGTH_SHORT).show();
            return;
        }

        if (isRunningModel) {
            Toast.makeText(this, R.string.sr_model_running, Toast.LENGTH_SHORT).show();
            return;
        }

        isRunningModel = true;
        progressBar.setVisibility(View.VISIBLE);
        btnExecute.setEnabled(false);
        tvOutputInfo.setText(R.string.sr_processing);

        new Thread(() -> {
            try {
                SuperResolutionExecutor.ModelExecutionResult result = modelExecutor.execute(inputBitmap);

                runOnUiThread(() -> {
                    isRunningModel = false;
                    progressBar.setVisibility(View.INVISIBLE);
                    btnExecute.setEnabled(true);

                    if (result != null && result.getOutputBitmap() != null) {
                        outputBitmap = result.getOutputBitmap();
                        Glide.with(this).load(outputBitmap).into(imgOutput);
                        tvOutputPlaceholder.setVisibility(View.GONE);
                        tvOutputInfo.setVisibility(View.VISIBLE);
                        tvOutputInfo.setText(result.getExecutionLog());
                        btnSave.setVisibility(View.VISIBLE);
                        Toast.makeText(this, R.string.sr_success, Toast.LENGTH_SHORT).show();
                    } else {
                        tvOutputInfo.setText(R.string.sr_failed);
                        Toast.makeText(this, R.string.sr_failed, Toast.LENGTH_SHORT).show();
                    }
                    updateExecuteButton();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    isRunningModel = false;
                    progressBar.setVisibility(View.INVISIBLE);
                    btnExecute.setEnabled(true);
                    tvOutputInfo.setText(getString(R.string.sr_error) + e.getMessage());
                    Toast.makeText(this, getString(R.string.sr_error) + e.getMessage(), Toast.LENGTH_SHORT).show();
                    updateExecuteButton();
                });
            }
        }).start();
    }

    private void saveOutputImage() {
        if (outputBitmap == null) {
            Toast.makeText(this, R.string.sr_no_output, Toast.LENGTH_SHORT).show();
            return;
        }

        try {
            File picturesDir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES);
            if (!picturesDir.exists()) picturesDir.mkdirs();

            String fileName = "SR_" + System.currentTimeMillis() + ".jpg";
            File outputFile = new File(picturesDir, fileName);

            FileOutputStream fos = new FileOutputStream(outputFile);
            outputBitmap.compress(Bitmap.CompressFormat.JPEG, 95, fos);
            fos.flush();
            fos.close();

            // Notify gallery
            Intent mediaScanIntent = new Intent(Intent.ACTION_MEDIA_SCANNER_SCAN_FILE);
            mediaScanIntent.setData(Uri.fromFile(outputFile));
            sendBroadcast(mediaScanIntent);

            Toast.makeText(this, getString(R.string.sr_save_success) + outputFile.getAbsolutePath(),
                    Toast.LENGTH_LONG).show();
            Log.i(TAG, "Saved to: " + outputFile.getAbsolutePath());
        } catch (Exception e) {
            Log.e(TAG, "Error saving image: " + e.getMessage());
            Toast.makeText(this, R.string.sr_save_fail, Toast.LENGTH_SHORT).show();
        }
    }

    // ==================== Activity Result ====================

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode == RESULT_OK) {
            if (RC_CHOOSE_PHOTO == requestCode) {
                if (data != null && data.getData() != null) {
                    this.imageUri = data.getData();
                    loadImageFromUri();
                }
            } else if (RC_CHOOSE_CAMERA == requestCode) {
                loadCameraImage();
            } else if (RC_PICK_MODEL == requestCode) {
                if (data != null && data.getData() != null) {
                    loadCustomModel(data.getData());
                }
            }
        }
    }

    private void loadImageFromUri() {
        try {
            InputStream is = getContentResolver().openInputStream(imageUri);
            Bitmap bitmap = BitmapFactory.decodeStream(is);
            if (bitmap != null) {
                inputBitmap = bitmap;
                Glide.with(this).load(inputBitmap).into(imgInput);
                tvInputPlaceholder.setVisibility(View.GONE);
                outputBitmap = null;
                imgOutput.setImageDrawable(null);
                tvOutputPlaceholder.setVisibility(View.VISIBLE);
                tvOutputInfo.setVisibility(View.GONE);
                btnSave.setVisibility(View.GONE);
                updateExecuteButton();
            } else {
                Toast.makeText(this, R.string.sr_load_fail, Toast.LENGTH_SHORT).show();
            }
        } catch (Exception e) {
            Log.e(TAG, "Error loading image: " + e.getMessage());
            Toast.makeText(this, R.string.sr_load_fail, Toast.LENGTH_SHORT).show();
        }
    }

    private void loadCameraImage() {
        try {
            InputStream is = getContentResolver().openInputStream(imageUri);
            Bitmap bitmap = BitmapFactory.decodeStream(is);
            if (bitmap != null) {
                inputBitmap = bitmap;
                Glide.with(this).load(inputBitmap).into(imgInput);
                tvInputPlaceholder.setVisibility(View.GONE);
                outputBitmap = null;
                imgOutput.setImageDrawable(null);
                tvOutputPlaceholder.setVisibility(View.VISIBLE);
                tvOutputInfo.setVisibility(View.GONE);
                btnSave.setVisibility(View.GONE);
                updateExecuteButton();
            } else {
                Toast.makeText(this, R.string.sr_load_fail, Toast.LENGTH_SHORT).show();
            }
        } catch (Exception e) {
            Log.e(TAG, "Error loading camera image: " + e.getMessage());
            Toast.makeText(this, R.string.sr_load_fail, Toast.LENGTH_SHORT).show();
        }
    }

    private void loadCustomModel(Uri modelUri) {
        progressBar.setVisibility(View.VISIBLE);
        new Thread(() -> {
            try {
                File dst = new File(getFilesDir(), "custom_sr.ms");
                try (InputStream in = getContentResolver().openInputStream(modelUri);
                     OutputStream out = new FileOutputStream(dst)) {
                    byte[] buf = new byte[8192];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }

                boolean ok = modelExecutor.loadCustomModel(dst.getAbsolutePath());
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    isInitialized = ok;
                    if (ok) {
                        Toast.makeText(this, R.string.sr_model_loaded, Toast.LENGTH_SHORT).show();
                    } else {
                        Toast.makeText(this, R.string.sr_model_load_fail, Toast.LENGTH_SHORT).show();
                    }
                    updateExecuteButton();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    Toast.makeText(this, R.string.sr_model_load_fail, Toast.LENGTH_SHORT).show();
                });
            }
        }).start();
    }

    private void updateExecuteButton() {
        boolean canExecute = inputBitmap != null && isInitialized && !isRunningModel;
        btnExecute.setEnabled(canExecute);
        btnExecute.setAlpha(canExecute ? 1.0f : 0.5f);
    }

    // ==================== Full-Screen Preview ====================

    private void showFullScreenPreview(Bitmap bitmap) {
        android.app.AlertDialog.Builder builder = new android.app.AlertDialog.Builder(this,
                android.R.style.Theme_Black_NoTitleBar_Fullscreen);
        android.widget.ImageView imageView = new android.widget.ImageView(this);
        imageView.setImageBitmap(bitmap);
        imageView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        imageView.setBackgroundColor(0xFF000000);
        builder.setView(imageView);
        android.app.AlertDialog dialog = builder.create();
        dialog.show();
        // Tap anywhere to dismiss
        imageView.setOnClickListener(v -> dialog.dismiss());
    }

    // ==================== Lifecycle ====================

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (modelExecutor != null) {
            modelExecutor.release();
        }
        if (inputBitmap != null && !inputBitmap.isRecycled() && inputBitmap != outputBitmap) {
            inputBitmap.recycle();
        }
        if (outputBitmap != null && !outputBitmap.isRecycled()) {
            outputBitmap.recycle();
        }
    }

    // ==================== Utility ====================

    private Integer getMaxWidthOfImage() {
        if (this.maxWidthOfImage == null) {
            if (this.isLandScape) {
                this.maxWidthOfImage = ((View) this.imgInput.getParent()).getHeight();
            } else {
                this.maxWidthOfImage = ((View) this.imgInput.getParent()).getWidth();
            }
        }
        return this.maxWidthOfImage;
    }

    private Integer getMaxHeightOfImage() {
        if (this.maxHeightOfImage == null) {
            if (this.isLandScape) {
                this.maxHeightOfImage = ((View) this.imgInput.getParent()).getWidth();
            } else {
                this.maxHeightOfImage = ((View) this.imgInput.getParent()).getHeight();
            }
        }
        return this.maxHeightOfImage;
    }
}
