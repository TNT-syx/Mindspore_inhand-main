package com.mindspore.imagetool;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Log;
import android.view.LayoutInflater;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.RadioGroup;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;
import androidx.recyclerview.widget.LinearLayoutManager;
import androidx.recyclerview.widget.RecyclerView;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.bumptech.glide.Glide;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

@Route(path = "/imagetool/ImageStitchActivity")
public class ImageStitchActivity extends AppCompatActivity {

    private static final String TAG = "ImageStitch";
    private static final int RC_PICK_IMAGES = 1;

    private RecyclerView recyclerImages;
    private Button btnSelect, btnStitch;
    private RadioGroup rgOrientation;
    private ProgressBar progressBar;
    private TextView tvInfo, tvStatus;

    private ImageAdapter adapter;
    private final List<Uri> imageUris = new ArrayList<>();

    // Max output dimensions to avoid OOM
    private static final int MAX_OUTPUT_PX = 4096;

    @Override
    protected void onCreate(@Nullable Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_image_stitch);

        Toolbar toolbar = findViewById(R.id.toolbar);
        toolbar.setTitle(getString(R.string.it_stitch_title));
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(v -> finish());

        recyclerImages = findViewById(R.id.recycler_images);
        btnSelect = findViewById(R.id.btn_select_images);
        btnStitch = findViewById(R.id.btn_stitch);
        rgOrientation = findViewById(R.id.rg_orientation);
        progressBar = findViewById(R.id.progress);
        tvInfo = findViewById(R.id.tv_info);
        tvStatus = findViewById(R.id.tv_status);

        recyclerImages.setLayoutManager(new LinearLayoutManager(this));
        adapter = new ImageAdapter();
        recyclerImages.setAdapter(adapter);

        btnSelect.setOnClickListener(v -> openImagePicker());
        btnStitch.setOnClickListener(v -> startStitching());
    }

    private void openImagePicker() {
        Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/*");
        intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(Intent.createChooser(intent, getString(R.string.it_stitch_select_images)), RC_PICK_IMAGES);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == RC_PICK_IMAGES && resultCode == RESULT_OK && data != null) {
            imageUris.clear();
            if (data.getClipData() != null) {
                int count = data.getClipData().getItemCount();
                for (int i = 0; i < count; i++) {
                    Uri uri = data.getClipData().getItemAt(i).getUri();
                    takeUriPermission(uri);
                    imageUris.add(uri);
                }
            } else if (data.getData() != null) {
                Uri uri = data.getData();
                takeUriPermission(uri);
                imageUris.add(uri);
            }
            Log.d(TAG, "Selected " + imageUris.size() + " images");
            updateImageList();
        }
    }

    /**
     * Take persistent read permission for the content URI so background thread can access it.
     */
    private void takeUriPermission(Uri uri) {
        try {
            final int flags = Intent.FLAG_GRANT_READ_URI_PERMISSION
                    | Intent.FLAG_GRANT_WRITE_URI_PERMISSION;
            getContentResolver().takePersistableUriPermission(uri, flags);
        } catch (Exception e) {
            Log.w(TAG, "Could not take persistable permission for: " + uri, e);
        }
    }

    private void updateImageList() {
        adapter.notifyDataSetChanged();
        boolean hasEnough = imageUris.size() >= 2;
        btnStitch.setEnabled(hasEnough);
        btnStitch.setAlpha(hasEnough ? 1.0f : 0.5f);
        tvInfo.setVisibility(imageUris.isEmpty() ? View.GONE : View.VISIBLE);
        if (!imageUris.isEmpty()) {
            tvInfo.setText(getString(R.string.it_stitch_selected, imageUris.size()));
        }
    }

    private void startStitching() {
        if (imageUris.size() < 2) {
            Toast.makeText(this, R.string.it_stitch_no_images, Toast.LENGTH_SHORT).show();
            return;
        }

        boolean isVertical = rgOrientation.getCheckedRadioButtonId() == R.id.rb_vertical;

        progressBar.setVisibility(View.VISIBLE);
        btnStitch.setEnabled(false);
        tvStatus.setVisibility(View.VISIBLE);
        tvStatus.setText(R.string.it_stitch_processing);

        new Thread(() -> {
            try {
                // Decode all bitmaps
                List<Bitmap> bitmaps = new ArrayList<>();
                int totalW = 0, totalH = 0;
                int maxW = 0, maxH = 0;

                for (Uri uri : imageUris) {
                    InputStream is = getContentResolver().openInputStream(uri);
                    Bitmap bmp = BitmapFactory.decodeStream(is);
                    if (is != null) is.close();
                    if (bmp == null) continue;
                    bitmaps.add(bmp);

                    if (isVertical) {
                        totalH += bmp.getHeight();
                        maxW = Math.max(maxW, bmp.getWidth());
                    } else {
                        totalW += bmp.getWidth();
                        maxH = Math.max(maxH, bmp.getHeight());
                    }
                }

                if (bitmaps.size() < 2) {
                    runOnUiThread(() -> {
                        Toast.makeText(this, R.string.it_stitch_fail, Toast.LENGTH_SHORT).show();
                        tvStatus.setText(R.string.it_stitch_fail);
                    });
                    return;
                }

                // Calculate output dimensions (scale if too large)
                int outW, outH;
                if (isVertical) {
                    outW = maxW;
                    outH = totalH;
                } else {
                    outW = totalW;
                    outH = maxH;
                }

                // Scale down if exceeds max to avoid OOM
                float scale = 1.0f;
                if (outW > MAX_OUTPUT_PX || outH > MAX_OUTPUT_PX) {
                    scale = Math.min((float) MAX_OUTPUT_PX / outW,
                            (float) MAX_OUTPUT_PX / outH);
                }

                outW = (int) (outW * scale);
                outH = (int) (outH * scale);

                // Create output bitmap and canvas
                Bitmap result = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888);
                Canvas canvas = new Canvas(result);
                canvas.drawColor(0xFFFFFFFF); // white background

                int pos = 0;
                for (Bitmap bmp : bitmaps) {
                    int bw = Math.round(bmp.getWidth() * scale);
                    int bh = Math.round(bmp.getHeight() * scale);
                    Bitmap scaled = Bitmap.createScaledBitmap(bmp, bw, bh, true);

                    if (isVertical) {
                        int left = (outW - bw) / 2;
                        canvas.drawBitmap(scaled, left, pos, null);
                        pos += bh;
                    } else {
                        canvas.drawBitmap(scaled, pos, 0, null);
                        pos += bw;
                    }

                    if (scaled != bmp) scaled.recycle();
                    bmp.recycle();
                }

                // Save result
                File picturesDir = Environment.getExternalStoragePublicDirectory(
                        Environment.DIRECTORY_PICTURES);
                if (!picturesDir.exists()) picturesDir.mkdirs();
                String fileName = "STITCH_" + System.currentTimeMillis() + ".jpg";
                File outFile = new File(picturesDir, fileName);
                FileOutputStream fos = new FileOutputStream(outFile);
                result.compress(Bitmap.CompressFormat.JPEG, 95, fos);
                fos.flush();
                fos.close();

                // Notify gallery
                Intent mediaScanIntent = new Intent(Intent.ACTION_MEDIA_SCANNER_SCAN_FILE);
                mediaScanIntent.setData(Uri.fromFile(outFile));
                sendBroadcast(mediaScanIntent);

                result.recycle();

                final String savedPath = outFile.getAbsolutePath();
                runOnUiThread(() -> {
                    Toast.makeText(this, getString(R.string.it_stitch_success, savedPath),
                            Toast.LENGTH_LONG).show();
                    tvStatus.setText(getString(R.string.it_stitch_success, savedPath));
                });

            } catch (Exception e) {
                Log.e(TAG, "Stitching failed", e);
                runOnUiThread(() -> {
                    Toast.makeText(this, R.string.it_stitch_fail, Toast.LENGTH_SHORT).show();
                    tvStatus.setText(R.string.it_stitch_fail);
                });
            } finally {
                runOnUiThread(() -> {
                    progressBar.setVisibility(View.GONE);
                    btnStitch.setEnabled(true);
                });
            }
        }).start();
    }

    // ==================== RecyclerView Adapter ====================

    private class ImageAdapter extends RecyclerView.Adapter<ImageAdapter.ViewHolder> {

        @NonNull
        @Override
        public ViewHolder onCreateViewHolder(@NonNull ViewGroup parent, int viewType) {
            View view = LayoutInflater.from(parent.getContext())
                    .inflate(R.layout.item_image_picker, parent, false);
            return new ViewHolder(view);
        }

        @Override
        public void onBindViewHolder(@NonNull ViewHolder holder, int position) {
            Uri uri = imageUris.get(position);
            Glide.with(ImageStitchActivity.this)
                    .load(uri)
                    .centerCrop()
                    .into(holder.ivThumb);

            holder.tvPage.setText(getString(R.string.it_stitch_page, position + 1));

            holder.btnDelete.setOnClickListener(v -> {
                imageUris.remove(position);
                notifyDataSetChanged();
                updateImageList();
            });
        }

        @Override
        public int getItemCount() {
            return imageUris.size();
        }

        class ViewHolder extends RecyclerView.ViewHolder {
            ImageView ivThumb;
            TextView tvPage;
            Button btnDelete;

            ViewHolder(View itemView) {
                super(itemView);
                ivThumb = itemView.findViewById(R.id.iv_thumb);
                tvPage = itemView.findViewById(R.id.tv_index);
                btnDelete = itemView.findViewById(R.id.btn_delete);
            }
        }
    }
}
