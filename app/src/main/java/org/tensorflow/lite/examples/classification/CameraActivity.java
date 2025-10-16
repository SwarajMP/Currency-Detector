/*
 * Copyright 2019 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.tensorflow.lite.examples.classification;

import android.Manifest;
import android.app.Fragment;
import android.content.Context;
import android.content.pm.PackageManager;
import android.hardware.Camera;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.Image.Plane;
import android.media.ImageReader;
import android.media.ImageReader.OnImageAvailableListener;
import android.media.MediaPlayer;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Trace;
import android.util.Size;
import android.view.Surface;
import android.view.View;
import android.view.ViewTreeObserver;
import android.view.WindowManager;
import android.widget.AdapterView;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.annotation.UiThread;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;

import com.google.android.material.bottomsheet.BottomSheetBehavior;

import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.tensorflow.lite.examples.classification.env.ImageUtils;
import org.tensorflow.lite.examples.classification.env.Logger;
import org.tensorflow.lite.examples.classification.tflite.Classifier.Device;
import org.tensorflow.lite.examples.classification.tflite.Classifier.Model;
import org.tensorflow.lite.examples.classification.tflite.Classifier.Recognition;

public abstract class CameraActivity extends AppCompatActivity
        implements OnImageAvailableListener,
        Camera.PreviewCallback,
        View.OnClickListener,
        AdapterView.OnItemSelectedListener {
  private static final Logger LOGGER = new Logger();

  private static final int PERMISSIONS_REQUEST = 1;
  private static final String PERMISSION_CAMERA = Manifest.permission.CAMERA;

  protected int previewWidth = 0;
  protected int previewHeight = 0;
  private Handler handler;
  private HandlerThread handlerThread;
  private boolean useCamera2API;
  private boolean isProcessingFrame = false;
  private byte[][] yuvBytes = new byte[3][];
  private int[] rgbBytes = null;
  private int yRowStride;
  private Runnable postInferenceCallback;
  private Runnable imageConverter;
  private LinearLayout bottomSheetLayout;
  private LinearLayout gestureLayout;
  private BottomSheetBehavior sheetBehavior;
  protected TextView recognitionTextView,
          recognition1TextView,
          recognition2TextView,
          recognitionValueTextView,
          recognition1ValueTextView,
          recognition2ValueTextView;
  protected TextView frameValueTextView,
          cropValueTextView,
          cameraResolutionTextView,
          rotationTextView,
          inferenceTimeTextView;
  protected ImageView bottomSheetArrowImageView;
  private ImageView plusImageView, minusImageView;
  private Spinner modelSpinner;
  private Spinner deviceSpinner;
  private TextView threadsTextView;
  private Model model = Model.FLOAT;
  private Device device = Device.CPU;
  private int numThreads = -1;

  // MODIFIED: Timestamp for the last successful detection to implement a cooldown.
  private long lastDetectionTimestamp = 0;
  // MODIFIED: Cooldown period in milliseconds. 1500ms = 1.5 seconds.
  // This prevents the same note from being counted rapidly. Adjust if needed.
  private static final long DETECTION_COOLDOWN_MS = 1500;

  // MODIFIED: Confidence threshold. Only count a note if confidence is higher than this.
  // Set this to 0.95f for 95% or 0.90f for 90%.
  private static final float MINIMUM_CONFIDENCE_THRESHOLD = 0.95f;

  // UI and data variables for counting
  private TextView totalAmountTextView;
  private TextView count10TextView, count20TextView, count50TextView,
          count100TextView, count200TextView, count500TextView;
  private Button resetButton;
  private Map<String, Integer> noteCounts;
  private int totalAmount = 0;

  @Override
  protected void onCreate(final Bundle savedInstanceState) {
    LOGGER.d("onCreate " + this);
    super.onCreate(null);
    getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

    setContentView(R.layout.activity_camera);
    Toolbar toolbar = findViewById(R.id.toolbar);
    setSupportActionBar(toolbar);
    getSupportActionBar().setDisplayShowTitleEnabled(false);

    if (hasPermission()) {
      setFragment();
    } else {
      requestPermission();
    }

    threadsTextView = findViewById(R.id.threads);
    plusImageView = findViewById(R.id.plus);
    minusImageView = findViewById(R.id.minus);
    modelSpinner = findViewById(R.id.model_spinner);
    deviceSpinner = findViewById(R.id.device_spinner);
    bottomSheetLayout = findViewById(R.id.bottom_sheet_layout);
    gestureLayout = findViewById(R.id.gesture_layout);
    sheetBehavior = BottomSheetBehavior.from(bottomSheetLayout);
    bottomSheetArrowImageView = findViewById(R.id.bottom_sheet_arrow);

    // Initialize counting UI elements
    totalAmountTextView = findViewById(R.id.total_amount_text_view);
    resetButton = findViewById(R.id.reset_button);
    count10TextView = findViewById(R.id.count_10_text_view);
    count20TextView = findViewById(R.id.count_20_text_view);
    count50TextView = findViewById(R.id.count_50_text_view);
    count100TextView = findViewById(R.id.count_100_text_view);
    count200TextView = findViewById(R.id.count_200_text_view);
    count500TextView = findViewById(R.id.count_500_text_view);

    // Initialize note counts and reset button listener
    initializeCounts();
    resetButton.setOnClickListener(v -> resetCounts());

    ViewTreeObserver vto = gestureLayout.getViewTreeObserver();
    vto.addOnGlobalLayoutListener(
            new ViewTreeObserver.OnGlobalLayoutListener() {
              @Override
              public void onGlobalLayout() {
                if (Build.VERSION.SDK_INT < Build.VERSION_CODES.JELLY_BEAN) {
                  gestureLayout.getViewTreeObserver().removeGlobalOnLayoutListener(this);
                } else {
                  gestureLayout.getViewTreeObserver().removeOnGlobalLayoutListener(this);
                }
                int height = gestureLayout.getMeasuredHeight();
                sheetBehavior.setPeekHeight(height);
              }
            });
    sheetBehavior.setHideable(false);

    sheetBehavior.setBottomSheetCallback(
            new BottomSheetBehavior.BottomSheetCallback() {
              @Override
              public void onStateChanged(@NonNull View bottomSheet, int newState) {
                switch (newState) {
                  case BottomSheetBehavior.STATE_HIDDEN: break;
                  case BottomSheetBehavior.STATE_EXPANDED:
                    bottomSheetArrowImageView.setImageResource(R.drawable.icn_chevron_down); break;
                  case BottomSheetBehavior.STATE_COLLAPSED:
                    bottomSheetArrowImageView.setImageResource(R.drawable.icn_chevron_up); break;
                  case BottomSheetBehavior.STATE_DRAGGING: break;
                  case BottomSheetBehavior.STATE_SETTLING:
                    bottomSheetArrowImageView.setImageResource(R.drawable.icn_chevron_up); break;
                }
              }

              @Override
              public void onSlide(@NonNull View bottomSheet, float slideOffset) {}
            });

    recognitionTextView = findViewById(R.id.detected_item);
    recognitionValueTextView = findViewById(R.id.detected_item_value);
    recognition1TextView = findViewById(R.id.detected_item1);
    recognition1ValueTextView = findViewById(R.id.detected_item1_value);
    recognition2TextView = findViewById(R.id.detected_item2);
    recognition2ValueTextView = findViewById(R.id.detected_item2_value);
    frameValueTextView = findViewById(R.id.frame_info);
    cropValueTextView = findViewById(R.id.crop_info);
    cameraResolutionTextView = findViewById(R.id.view_info);
    rotationTextView = findViewById(R.id.rotation_info);
    inferenceTimeTextView = findViewById(R.id.inference_info);
    modelSpinner.setOnItemSelectedListener(this);
    deviceSpinner.setOnItemSelectedListener(this);
    plusImageView.setOnClickListener(this);
    minusImageView.setOnClickListener(this);
    model = Model.valueOf(modelSpinner.getSelectedItem().toString().toUpperCase());
    device = Device.valueOf(deviceSpinner.getSelectedItem().toString());
    numThreads = Integer.parseInt(threadsTextView.getText().toString().trim());
  }

  @Override
  public synchronized void onResume() {
    LOGGER.d("onResume " + this);
    super.onResume();
    handlerThread = new HandlerThread("inference");
    handlerThread.start();
    handler = new Handler(handlerThread.getLooper());
  }

  private void initializeCounts() {
    noteCounts = new HashMap<>();
    // IMPORTANT: The keys here ("10", "100", "500") MUST EXACTLY MATCH
    // the labels in your model's .txt file.
    noteCounts.put("10", 0);
    noteCounts.put("20", 0);
    noteCounts.put("50", 0);
    noteCounts.put("100", 0);
    noteCounts.put("200", 0);
    noteCounts.put("500", 0);
    updateCountUI(); // Set initial text
  }

  private void resetCounts() {
    totalAmount = 0;
    initializeCounts(); // Resets all individual counts to 0 and updates UI
    Toast.makeText(this, "Counts Reset", Toast.LENGTH_SHORT).show();
  }

  private void updateCountUI() {
    totalAmountTextView.setText(String.format("Total: ₹%d", totalAmount));
    count10TextView.setText(String.format("₹10 x %d", noteCounts.get("10")));
    count20TextView.setText(String.format("₹20 x %d", noteCounts.get("20")));
    count50TextView.setText(String.format("₹50 x %d", noteCounts.get("50")));
    count100TextView.setText(String.format("₹100 x %d", noteCounts.get("100")));
    count200TextView.setText(String.format("₹200 x %d", noteCounts.get("200")));
    count500TextView.setText(String.format("₹500 x %d", noteCounts.get("500")));
  }

  private void handleDetection(String detectedLabel) {
    int noteValue = Integer.parseInt(detectedLabel);

    int currentCount = noteCounts.get(detectedLabel);
    noteCounts.put(detectedLabel, currentCount + 1);
    totalAmount += noteValue;

    updateCountUI();
  }

  @UiThread
  protected void showResultsInBottomSheet(List<Recognition> results) {
    if (results != null && !results.isEmpty()) {
      Recognition recognition = results.get(0);
      if (recognition != null) {
        if (recognition.getTitle() != null) recognitionTextView.setText(recognition.getTitle());
        if (recognition.getConfidence() != null)
          recognitionValueTextView.setText(
                  String.format("%.2f", (100 * recognition.getConfidence())) + "%");

        // MODIFIED: THIS IS THE NEW CORE LOGIC WITH COOLDOWN
        long currentTime = System.currentTimeMillis();
        // Check 1: Is confidence high enough?
        // Check 2: Has enough time passed since the last detection?
        if (recognition.getConfidence() != null &&
                recognition.getConfidence() > MINIMUM_CONFIDENCE_THRESHOLD &&
                (currentTime - lastDetectionTimestamp) > DETECTION_COOLDOWN_MS) {

          String detectedLabel = recognition.getTitle();
          // Check if the label is one of the notes we want to count
          if(noteCounts.containsKey(detectedLabel)) {
            // If all checks pass, handle the detection and update the timestamp
            handleDetection(detectedLabel);
            lastDetectionTimestamp = currentTime;
          }
        }
      }

      // Display the other top results (unchanged from before)
      Recognition recognition1 = results.size() >= 2 ? results.get(1) : null;
      if (recognition1 != null) {
        if (recognition1.getTitle() != null) recognition1TextView.setText(recognition1.getTitle());
        if (recognition1.getConfidence() != null)
          recognition1ValueTextView.setText(
                  String.format("%.2f", (100 * recognition1.getConfidence())) + "%");
      } else {
        recognition1TextView.setText("");
        recognition1ValueTextView.setText("");
      }

      Recognition recognition2 = results.size() >= 3 ? results.get(2) : null;
      if (recognition2 != null) {
        if (recognition2.getTitle() != null) recognition2TextView.setText(recognition2.getTitle());
        if (recognition2.getConfidence() != null)
          recognition2ValueTextView.setText(
                  String.format("%.2f", (100 * recognition2.getConfidence())) + "%");
      } else {
        recognition2TextView.setText("");
        recognition2ValueTextView.setText("");
      }
    }
  }

  protected int[] getRgbBytes() { imageConverter.run(); return rgbBytes; }
  protected int getLuminanceStride() { return yRowStride; }
  protected byte[] getLuminance() { return yuvBytes[0]; }
  @Override
  public void onPreviewFrame(final byte[] bytes, final Camera camera) {
    if (isProcessingFrame) { LOGGER.w("Dropping frame!"); return; }
    try { if (rgbBytes == null) { Camera.Size previewSize = camera.getParameters().getPreviewSize(); previewHeight = previewSize.height; previewWidth = previewSize.width; rgbBytes = new int[previewWidth * previewHeight]; onPreviewSizeChosen(new Size(previewSize.width, previewSize.height), 90); }
    } catch (final Exception e) { LOGGER.e(e, "Exception!"); return; }
    isProcessingFrame = true; yuvBytes[0] = bytes; yRowStride = previewWidth;
    imageConverter = () -> ImageUtils.convertYUV420SPToARGB8888(bytes, previewWidth, previewHeight, rgbBytes);
    postInferenceCallback = () -> { camera.addCallbackBuffer(bytes); isProcessingFrame = false; };
    processImage();
  }
  @Override
  public void onImageAvailable(final ImageReader reader) {
    if (previewWidth == 0 || previewHeight == 0) { return; }
    if (rgbBytes == null) { rgbBytes = new int[previewWidth * previewHeight]; }
    try {
      final Image image = reader.acquireLatestImage();
      if (image == null) { return; }
      if (isProcessingFrame) { image.close(); return; }
      isProcessingFrame = true; Trace.beginSection("imageAvailable"); final Plane[] planes = image.getPlanes(); fillBytes(planes, yuvBytes); yRowStride = planes[0].getRowStride();
      final int uvRowStride = planes[1].getRowStride(); final int uvPixelStride = planes[1].getPixelStride();
      imageConverter = () -> ImageUtils.convertYUV420ToARGB8888(yuvBytes[0], yuvBytes[1], yuvBytes[2], previewWidth, previewHeight, yRowStride, uvRowStride, uvPixelStride, rgbBytes);
      postInferenceCallback = () -> { image.close(); isProcessingFrame = false; };
      processImage();
    } catch (final Exception e) { LOGGER.e(e, "Exception!"); Trace.endSection(); return; }
    Trace.endSection();
  }
  @Override
  public synchronized void onStart() { LOGGER.d("onStart " + this); super.onStart(); }
  @Override
  public synchronized void onPause() {
    LOGGER.d("onPause " + this);
    if (handlerThread != null) {
      handlerThread.quitSafely();
      try { handlerThread.join(); handlerThread = null; handler = null;
      } catch (final InterruptedException e) { LOGGER.e(e, "Exception!"); }
    }
    super.onPause();
  }
  @Override
  public synchronized void onStop() { LOGGER.d("onStop " + this); super.onStop(); }
  @Override
  public synchronized void onDestroy() { LOGGER.d("onDestroy " + this); super.onDestroy(); }
  protected synchronized void runInBackground(final Runnable r) { if (handler != null) { handler.post(r); } }
  @Override
  public void onRequestPermissionsResult(final int requestCode, @NonNull final String[] permissions, @NonNull final int[] grantResults) {
    super.onRequestPermissionsResult(requestCode, permissions, grantResults);
    if (requestCode == PERMISSIONS_REQUEST) { if (allPermissionsGranted(grantResults)) { setFragment(); } else { requestPermission(); } }
  }
  private static boolean allPermissionsGranted(final int[] grantResults) { for (int result : grantResults) { if (result != PackageManager.PERMISSION_GRANTED) { return false; } } return true; }
  private boolean hasPermission() { if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) { return checkSelfPermission(PERMISSION_CAMERA) == PackageManager.PERMISSION_GRANTED; } else { return true; } }
  private void requestPermission() {
    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
      if (shouldShowRequestPermissionRationale(PERMISSION_CAMERA)) { Toast.makeText(CameraActivity.this, "Camera permission is required for this demo", Toast.LENGTH_LONG).show(); }
      requestPermissions(new String[]{PERMISSION_CAMERA}, PERMISSIONS_REQUEST);
    }
  }
  private boolean isHardwareLevelSupported(CameraCharacteristics characteristics, int requiredLevel) {
    int deviceLevel = characteristics.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL);
    if (deviceLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY) { return requiredLevel == deviceLevel; }
    return requiredLevel <= deviceLevel;
  }
  private String chooseCamera() {
    final CameraManager manager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
    try {
      for (final String cameraId : manager.getCameraIdList()) {
        final CameraCharacteristics characteristics = manager.getCameraCharacteristics(cameraId);
        final Integer facing = characteristics.get(CameraCharacteristics.LENS_FACING);
        if (facing != null && facing == CameraCharacteristics.LENS_FACING_FRONT) { continue; }
        final StreamConfigurationMap map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
        if (map == null) { continue; }
        useCamera2API = (facing == CameraCharacteristics.LENS_FACING_EXTERNAL) || isHardwareLevelSupported(characteristics, CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL);
        LOGGER.i("Camera API lv2?: %s", useCamera2API);
        return cameraId;
      }
    } catch (CameraAccessException e) { LOGGER.e(e, "Not allowed to access camera"); }
    return null;
  }
  protected void setFragment() {
    String cameraId = chooseCamera();
    Fragment fragment;
    if (useCamera2API) {
      CameraConnectionFragment camera2Fragment = CameraConnectionFragment.newInstance((size, rotation) -> {
        previewHeight = size.getHeight();
        previewWidth = size.getWidth();
        CameraActivity.this.onPreviewSizeChosen(size, rotation);
      }, this, getLayoutId(), getDesiredPreviewFrameSize());
      camera2Fragment.setCamera(cameraId);
      fragment = camera2Fragment;
    } else {
      fragment = new LegacyCameraConnectionFragment(this, getLayoutId(), getDesiredPreviewFrameSize());
    }
    getFragmentManager().beginTransaction().replace(R.id.container, fragment).commit();
  }
  protected void fillBytes(final Plane[] planes, final byte[][] yuvBytes) {
    for (int i = 0; i < planes.length; ++i) {
      final ByteBuffer buffer = planes[i].getBuffer();
      if (yuvBytes[i] == null) {
        LOGGER.d("Initializing buffer %d at size %d", i, buffer.capacity());
        yuvBytes[i] = new byte[buffer.capacity()];
      }
      buffer.get(yuvBytes[i]);
    }
  }
  protected void readyForNextImage() { if (postInferenceCallback != null) { postInferenceCallback.run(); } }
  protected int getScreenOrientation() {
    switch (getWindowManager().getDefaultDisplay().getRotation()) {
      case Surface.ROTATION_270: return 270;
      case Surface.ROTATION_180: return 180;
      case Surface.ROTATION_90: return 90;
      default: return 0;
    }
  }
  protected void showFrameInfo(String frameInfo) { frameValueTextView.setText(frameInfo); }
  protected void showCropInfo(String cropInfo) { cropValueTextView.setText(cropInfo); }
  protected void showCameraResolution(String cameraInfo) { cameraResolutionTextView.setText(cameraInfo); }
  protected void showRotationInfo(String rotation) { rotationTextView.setText(rotation); }
  protected void showInference(String inferenceTime) { inferenceTimeTextView.setText(inferenceTime); }
  protected Model getModel() { return model; }
  private void setModel(Model model) { if (this.model != model) { LOGGER.d("Updating  model: " + model); this.model = model; onInferenceConfigurationChanged(); } }
  protected Device getDevice() { return device; }
  private void setDevice(Device device) {
    if (this.device != device) {
      LOGGER.d("Updating  device: " + device);
      this.device = device;
      final boolean threadsEnabled = device == Device.CPU;
      plusImageView.setEnabled(threadsEnabled);
      minusImageView.setEnabled(threadsEnabled);
      threadsTextView.setText(threadsEnabled ? String.valueOf(numThreads) : "N/A");
      onInferenceConfigurationChanged();
    }
  }
  protected int getNumThreads() { return numThreads; }
  private void setNumThreads(int numThreads) { if (this.numThreads != numThreads) { LOGGER.d("Updating  numThreads: " + numThreads); this.numThreads = numThreads; onInferenceConfigurationChanged(); } }
  protected abstract void processImage();
  protected abstract void onPreviewSizeChosen(final Size size, final int rotation);
  protected abstract int getLayoutId();
  protected abstract Size getDesiredPreviewFrameSize();
  protected abstract void onInferenceConfigurationChanged();
  @Override
  public void onClick(View v) {
    int id = v.getId();
    if (id == R.id.plus) {
      String threads = threadsTextView.getText().toString().trim();
      int numThreads = Integer.parseInt(threads);
      if (numThreads >= 9) return;
      setNumThreads(++numThreads);
      threadsTextView.setText(String.valueOf(numThreads));
    } else if (id == R.id.minus) {
      String threads = threadsTextView.getText().toString().trim();
      int numThreads = Integer.parseInt(threads);
      if (numThreads == 1) {
        return;
      }
      setNumThreads(--numThreads);
      threadsTextView.setText(String.valueOf(numThreads));
    }
  }
  @Override
  public void onItemSelected(AdapterView<?> parent, View view, int pos, long id) {
    if (parent == modelSpinner) {
      setModel(Model.valueOf(parent.getItemAtPosition(pos).toString().toUpperCase()));
    } else if (parent == deviceSpinner) {
      setDevice(Device.valueOf(parent.getItemAtPosition(pos).toString()));
    }
  }
  @Override
  public void onNothingSelected(AdapterView<?> parent) { }
}