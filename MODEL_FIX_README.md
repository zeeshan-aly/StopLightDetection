# Traffic Light Detection Model Fix

## What Was Fixed

The Android implementation has been updated to handle tensor size mismatches and support both classification and object detection models. Here's what was changed:

### 1. Adaptive Model Detection
- **Auto-detects input tensor dimensions** at runtime instead of using hardcoded 320×320
- **Identifies model type** (classification vs object detection) based on output tensor structure
- **Handles both model types** with appropriate inference paths

### 2. Fixed Tensor Size Issues
- **Dynamic input sizing**: `INPUT_WIDTH` and `INPUT_HEIGHT` are now detected from the model
- **Proper preprocessing**: Image preprocessing now uses the correct model input dimensions
- **Correct output handling**: Output tensor sizes are determined at runtime

### 3. Class ID Mapping Fixed
- Updated `labels.txt` to contain: `Red`, `Yellow`, `Green` (matching indices 0, 1, 2)
- Added traffic light class mapping: `0 → Red`, `1 → Yellow`, `2 → Green`
- Supports both label-based and ID-based classification

### 4. Enhanced Error Handling
- **Adaptive inference**: Falls back between classification and object detection approaches
- **Better error messages**: More descriptive error logging for debugging
- **Graceful degradation**: Continues working even if model analysis fails

## New Features

### ModelDebugUtil
A new utility class (`ModelDebugUtil.kt`) provides:
- **Model structure analysis**: Input/output tensor shapes, types, and quantization
- **Mismatch detection**: Automatically detects size mismatches
- **Recommendations**: Suggests fixes for common issues

### Usage Example
```kotlin
// Analyze the model (call this during initialization or debugging)
val analysisResult = ModelDebugUtil.analyzeModel(context)
val report = ModelDebugUtil.generateReport(analysisResult)
Log.d("ModelAnalysis", report)
```

## Testing the Fix

1. **Build and run the app**:
   ```bash
   ./gradlew build
   ```

2. **Check the logs** when the model initializes:
   - Look for "TrafficLightClassifier" logs showing detected model type and input size
   - Any tensor size mismatches will be logged as warnings

3. **Test with an image**:
   - The app should now work without the "IllegalArgumentException: Cannot copy to a TensorFlowLite tensor" error
   - Classification results should show proper Red/Yellow/Green labels

## Common Model Types Supported

### Classification Model
- **Input**: `[1, height, width, 3]` (e.g., `[1, 224, 224, 3]`)
- **Output**: `[1, num_classes]` (e.g., `[1, 3]` for Red/Yellow/Green)

### Object Detection Model
- **Input**: `[1, height, width, 3]` (e.g., `[1, 300, 300, 3]`)
- **Outputs**: 
  - `detection_boxes`: `[1, max_detections, 4]`
  - `detection_classes`: `[1, max_detections]`
  - `detection_scores`: `[1, max_detections]`
  - `num_detections`: `[1]` (optional)

## Troubleshooting

If you still experience issues:

1. **Check model compatibility**:
   ```kotlin
   val result = ModelDebugUtil.analyzeModel(context)
   Log.d("Debug", ModelDebugUtil.generateReport(result))
   ```

2. **Verify model file**: Ensure `stoplight.tflite` is in `app/src/main/assets/`

3. **Check input normalization**: The current implementation uses:
   - Mean: 127.5
   - Standard deviation: 127.5
   - Range: [-1, 1]

   If your model expects different normalization (e.g., [0, 1] or [0, 255]), update the `IMAGE_MEAN` and `IMAGE_STD` constants.

## Next Steps

1. **Test with your specific model** to ensure the auto-detection works correctly
2. **Adjust normalization parameters** if needed based on your model's training
3. **Add more sophisticated post-processing** if your model requires it (e.g., Non-Maximum Suppression for object detection)

The implementation is now robust and should handle various TensorFlow Lite models without hardcoded assumptions about tensor sizes.
