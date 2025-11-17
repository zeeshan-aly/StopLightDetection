# Traffic Light Detection - Debugging Guide

## Issue Analysis

Based on your screenshot, the app is classifying a **Green traffic light** as **Red** with **200% confidence**. This indicates two problems:

1. **Wrong classification** - incorrect normalization or model interpretation
2. **Invalid confidence values** - should be 0-100%, not 200%+

## Quick Fix Instructions

### 1. Check the Log Output (Most Important!)

Run the app and look for these logs in Android Studio's Logcat:

```
D/TrafficLightClassifier: Model initialized successfully
D/TrafficLightClassifier:   Model type: CLASSIFICATION (or OBJECT_DETECTION)
D/TrafficLightClassifier:   Input size: XXXxYYY
D/TrafficLightClassifier:   Labels: Red, Yellow, Green
D/TrafficLightClassifier:   Normalization approach: 1 ([-1, 1] range)

D/TrafficLightClassifier: MODEL ANALYSIS REPORT:
=== TRAFFIC LIGHT MODEL ANALYSIS ===
```

**This will tell us exactly what your model expects!**

### 2. Try Different Normalization Approaches

In `TrafficLightClassifier.kt`, change line 39:

```kotlin
// Current setting
private const val NORM_APPROACH = 1

// Try these alternatives:
private const val NORM_APPROACH = 2  // [0, 1] range
private const val NORM_APPROACH = 3  // [0, 255] range (no normalization)
private const val NORM_APPROACH = 4  // ImageNet normalization
```

**Test each one** and see which gives correct results.

### 3. Verify Model Output Logs

Look for these specific logs when you classify an image:

```
D/TrafficLightClassifier: Raw model output: [1.2, -0.5, 0.8, ...]
D/TrafficLightClassifier: Output range: min=-0.5, max=1.2
D/TrafficLightClassifier: Applying softmax to output values
D/TrafficLightClassifier: Class 0 (Red): confidence = 0.45
D/TrafficLightClassifier: Class 1 (Yellow): confidence = 0.15
D/TrafficLightClassifier: Class 2 (Green): confidence = 0.40
```

This will show us:
- What the model actually outputs
- Whether softmax is being applied
- The final confidence scores

## Common Issues & Solutions

### Issue 1: Wrong Input Normalization

**Symptom**: Wrong classifications (Green → Red)
**Solution**: Try different `NORM_APPROACH` values (1-4)

### Issue 2: Confidence > 100%

**Symptom**: "200% Confidence"
**Cause**: Raw model outputs not being processed with softmax
**Check**: Look for "Applying softmax" in logs

### Issue 3: Model Input Size Mismatch

**Symptom**: App crashes or tensor errors
**Check**: Look for "Detected input size" in logs
**Solution**: The code now auto-detects and adapts

### Issue 4: Wrong Class Mapping

**Symptom**: Labels don't match expected colors
**Check**: Look at "Labels:" in the log output
**Current mapping**: Index 0=Red, 1=Yellow, 2=Green

## Step-by-Step Debugging

1. **Run the app** and check Logcat for initialization logs
2. **Copy the "MODEL ANALYSIS REPORT"** - this shows your model structure
3. **Test with different normalization approaches** (change `NORM_APPROACH`)
4. **Look at raw model output values** when classifying
5. **Check if softmax is being applied**

## Expected Log Output (Correct Behavior)

```
D/TrafficLightClassifier: Model initialized successfully
D/TrafficLightClassifier:   Model type: CLASSIFICATION (3 classes)
D/TrafficLightClassifier:   Input size: 224x224  // or whatever your model expects
D/TrafficLightClassifier:   Labels: Red, Yellow, Green
D/TrafficLightClassifier:   Normalization approach: 2 ([0, 1] range)

// When classifying a green light:
D/TrafficLightClassifier: Raw model output: [0.1, 0.2, 0.7]
D/TrafficLightClassifier: Output range: min=0.1, max=0.7
D/TrafficLightClassifier: Class 0 (Red): confidence = 0.1
D/TrafficLightClassifier: Class 1 (Yellow): confidence = 0.2
D/TrafficLightClassifier: Class 2 (Green): confidence = 0.7
D/TrafficLightClassifier: Final classification results: [Green=0.7, Yellow=0.2, Red=0.1]
```

## Quick Test Plan

1. **Build and run** the current version
2. **Test with the Green light image** you showed
3. **Check logs** for model analysis report
4. **If still wrong**: Change `NORM_APPROACH` to 2, rebuild, test again
5. **If still wrong**: Change `NORM_APPROACH` to 3, rebuild, test again
6. **Share the logs** with me so I can see exactly what your model expects

## Next Steps

Once you test this, please share:
1. The **MODEL ANALYSIS REPORT** from the logs
2. The **Raw model output** values you see
3. Whether changing `NORM_APPROACH` helps

This will help me fine-tune the solution for your specific model!
