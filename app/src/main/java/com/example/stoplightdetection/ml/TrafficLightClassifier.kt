package com.example.stoplightdetection.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import android.net.Uri
import android.util.Log
import com.example.stoplightdetection.data.BoundingBox
import com.example.stoplightdetection.data.Classification
import com.example.stoplightdetection.data.ClassificationResult
import com.example.stoplightdetection.utils.ImageUtils
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.IOException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.system.measureTimeMillis

/**
 * TensorFlow Lite classifier for traffic light detection
 * Supports both classification and object detection models
 * Automatically adapts based on model output structure
 */
class TrafficLightClassifier(private val context: Context) {
    
    companion object {
        private const val TAG = "TrafficLightClassifier"
        private const val MODEL_FILE = "stoplight.tflite"
        private const val LABELS_FILE = "labels.txt"
        
        // Default input specifications - will be auto-detected
        private var INPUT_WIDTH = 320
        private var INPUT_HEIGHT = 320
        private const val PIXEL_SIZE = 3
        
        // Normalization approaches - try different ones
        private const val NORM_APPROACH = 2 // Testing different approaches systematically
        private const val TEST_ALL_APPROACHES = true // Set to true to test all approaches
        
        // Approach 1: [-1, 1] range (current)
        private const val IMAGE_MEAN_1 = 127.5f
        private const val IMAGE_STD_1 = 127.5f
        
        // Approach 2: [0, 1] range
        private const val IMAGE_MEAN_2 = 0f
        private const val IMAGE_STD_2 = 255f
        
        // Approach 3: No normalization [0, 255]
        private const val IMAGE_MEAN_3 = 0f
        private const val IMAGE_STD_3 = 1f
        
        // Approach 4: ImageNet normalization
        private const val IMAGE_MEAN_4 = 0f // Will be applied per channel
        private const val IMAGE_STD_4 = 1f   // Will be applied per channel
        
        // Output specifications
        private const val MAX_RESULTS = 10
        private const val MIN_CONFIDENCE = 0.008f  // Lowered to match model's output range
        
        // Traffic light class mapping (adjust based on your model)
        private val TRAFFIC_LIGHT_CLASSES = mapOf(
            0 to "Red",
            1 to "Yellow", 
            2 to "Green"
        )
    }
    
    private var interpreter: Interpreter? = null
    private var labels: List<String> = emptyList()
    private var isModelReady = false
    private var modelType: ModelType = ModelType.UNKNOWN
    
    // Model specifications detected at runtime
    private var inputTensorIndex = 0
    private var outputTensorIndices = mutableListOf<Int>()
    
    /**
     * Enum to represent different model types
     */
    private enum class ModelType {
        CLASSIFICATION,    // Single output tensor with class probabilities
        OBJECT_DETECTION,  // Multiple output tensors (boxes, classes, scores)
        UNKNOWN
    }
    
    /**
     * Initialize the classifier by loading the model and labels
     */
    suspend fun initialize(): Boolean = withContext(Dispatchers.IO) {
        try {
            // Load model
            val modelBuffer = loadModelFile()
            interpreter = Interpreter(modelBuffer)
            
            // Analyze model structure
            analyzeModelStructure()
            
            // Load labels
            labels = loadLabels()
            
            isModelReady = true
            Log.d(TAG, "Model initialized successfully")
            Log.d(TAG, "  Model type: $modelType")
            Log.d(TAG, "  Input size: ${INPUT_WIDTH}x${INPUT_HEIGHT}")
            Log.d(TAG, "  Labels: ${labels.joinToString(", ")}")
            Log.d(TAG, "  Normalization approach: $NORM_APPROACH (${getNormalizationDescription()})")
            
            // Debug: Run model analysis
            try {
                val debugResult = ModelDebugUtil.analyzeModel(context)
                val report = ModelDebugUtil.generateReport(debugResult)
                Log.d(TAG, "\nMODEL ANALYSIS REPORT:\n$report")
            } catch (e: Exception) {
                Log.w(TAG, "Could not run model analysis", e)
            }
            
            true
        } catch (e: Exception) {
            Log.e(TAG, "Error initializing model", e)
            isModelReady = false
            false
        }
    }
    
    /**
     * Analyze the model structure to determine input/output specifications
     */
    private fun analyzeModelStructure() {
        val interpreter = this.interpreter ?: return
        
        try {
            // Get input tensor details
            val inputTensor = interpreter.getInputTensor(0)
            val inputShape = inputTensor.shape()
            
            if (inputShape.size >= 3) {
                // Shape is typically [batch, height, width, channels] or [batch, channels, height, width]
                if (inputShape.size == 4) {
                    INPUT_HEIGHT = inputShape[1]
                    INPUT_WIDTH = inputShape[2]
                    Log.d(TAG, "Detected input size: ${INPUT_WIDTH}x${INPUT_HEIGHT}")
                }
            }
            
            // Analyze output tensors
            val outputTensorCount = interpreter.outputTensorCount
            Log.d(TAG, "Output tensor count: $outputTensorCount")
            
            if (outputTensorCount == 1) {
                // Likely classification model
                val outputTensor = interpreter.getOutputTensor(0)
                val outputShape = outputTensor.shape()
                Log.d(TAG, "Output shape: ${outputShape.contentToString()}")
                modelType = ModelType.CLASSIFICATION
            } else if (outputTensorCount >= 3) {
                // Likely object detection model
                modelType = ModelType.OBJECT_DETECTION
                Log.d(TAG, "Detected object detection model with $outputTensorCount outputs")
                for (i in 0 until outputTensorCount) {
                    val outputTensor = interpreter.getOutputTensor(i)
                    val outputShape = outputTensor.shape()
                    Log.d(TAG, "Output $i shape: ${outputShape.contentToString()}")
                }
            } else {
                Log.w(TAG, "Unknown model type with $outputTensorCount outputs")
            }
            
        } catch (e: Exception) {
            Log.w(TAG, "Could not analyze model structure, using defaults", e)
        }
    }
    
    /**
     * Classify an image from drawable resources
     */
    suspend fun classifyImage(resourceId: Int): ClassificationResult = withContext(Dispatchers.Default) {
        if (!isModelReady) {
            return@withContext ClassificationResult(emptyList())
        }
        
        val bitmap = BitmapFactory.decodeResource(context.resources, resourceId)
        classifyBitmap(bitmap)
    }
    
    /**
     * Classify an image from URI (e.g., gallery image)
     */
    suspend fun classifyImageFromUri(uri: Uri): ClassificationResult = withContext(Dispatchers.Default) {
        if (!isModelReady) {
            return@withContext ClassificationResult(emptyList())
        }
        
        try {
            val bitmap = ImageUtils.uriToBitmap(context, uri)
            if (bitmap != null && ImageUtils.isValidBitmap(bitmap)) {
                classifyBitmap(bitmap)
            } else {
                Log.e(TAG, "Failed to load bitmap from URI")
                ClassificationResult(emptyList())
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error loading image from URI", e)
            ClassificationResult(emptyList())
        }
    }
    
        /**
     * Classify a bitmap image
     */
    suspend fun classifyBitmap(bitmap: Bitmap): ClassificationResult = withContext(Dispatchers.Default) {
        if (!isModelReady) {
            return@withContext ClassificationResult(emptyList())
        }
        
        var classifications: List<Classification> = emptyList()
        val processingTime = measureTimeMillis {
            try {
                if (TEST_ALL_APPROACHES) {
                    // Test all normalization approaches and return the best result
                    classifications = testAllNormalizationApproaches(bitmap)
                } else {
                    // Use the single selected approach
                    val input = preprocessImage(bitmap)
                    
                    // Run inference based on model type
                    Log.d(TAG, "Running inference with model type: $modelType")
                    classifications = when (modelType) {
                        ModelType.CLASSIFICATION -> {
                            Log.d(TAG, "Using classification inference path")
                            runClassificationInference(input)
                        }
                        ModelType.OBJECT_DETECTION -> {
                            Log.d(TAG, "Using object detection inference path")
                            runObjectDetectionInference(input)
                        }
                        ModelType.UNKNOWN -> {
                            Log.d(TAG, "Model type unknown, trying adaptive inference")
                            tryAdaptiveInference(input)
                        }
                    }
                }
                
            } catch (e: Exception) {
                Log.e(TAG, "Error during classification: ${e.message}", e)
                classifications = emptyList()
            }
        }
        
        ClassificationResult(classifications, processingTime)
    }
    
    /**
     * Test all normalization approaches and return the best result
     */
    private suspend fun testAllNormalizationApproaches(bitmap: Bitmap): List<Classification> {
        Log.d(TAG, "=== TESTING ALL NORMALIZATION APPROACHES ===")
        
        val approaches = listOf(1, 2, 3, 4)
        var bestResult: List<Classification> = emptyList()
        var bestScore = 0f
        var bestApproach = 1
        
        for (approach in approaches) {
            Log.d(TAG, "Testing normalization approach $approach: ${getNormalizationDescription(approach)}")
            
            try {
                val input = preprocessImageWithApproach(bitmap, approach)
                val result = when (modelType) {
                    ModelType.OBJECT_DETECTION -> runObjectDetectionInference(input)
                    ModelType.CLASSIFICATION -> runClassificationInference(input)
                    ModelType.UNKNOWN -> tryAdaptiveInference(input)
                }
                
                // Calculate total confidence score for this approach
                val totalConfidence = result.sumOf { it.confidence.toDouble() }.toFloat()
                val maxConfidence = result.maxOfOrNull { it.confidence } ?: 0f
                val detectionCount = result.size
                
                // Composite score: prioritize max confidence, then total confidence, then count
                val compositeScore = maxConfidence * 2 + totalConfidence * 0.5f + detectionCount * 0.1f
                
                Log.d(TAG, "  Approach $approach results:")
                Log.d(TAG, "    Detections: $detectionCount")
                Log.d(TAG, "    Max confidence: $maxConfidence")
                Log.d(TAG, "    Total confidence: $totalConfidence")
                Log.d(TAG, "    Composite score: $compositeScore")
                Log.d(TAG, "    Classifications: ${result.map { "${it.label}=${it.confidence}" }}")
                
                if (compositeScore > bestScore || (compositeScore == bestScore && result.isNotEmpty())) {
                    bestResult = result
                    bestScore = compositeScore
                    bestApproach = approach
                    Log.d(TAG, "  ✅ New best approach: $approach")
                } else {
                    Log.d(TAG, "  ❌ Not better than current best")
                }
                
            } catch (e: Exception) {
                Log.e(TAG, "  ❌ Approach $approach failed: ${e.message}")
            }
            
            Log.d(TAG, "")
        }
        
        Log.d(TAG, "=== FINAL RESULT ===")
        Log.d(TAG, "Best approach: $bestApproach (${getNormalizationDescription(bestApproach)})")
        Log.d(TAG, "Best score: $bestScore")
        Log.d(TAG, "Final result: ${bestResult.map { "${it.label}=${it.confidence}" }}")
        
        return bestResult
    }
    
    /**
     * Preprocess image with a specific normalization approach
     */
    private fun preprocessImageWithApproach(bitmap: Bitmap, approach: Int): ByteBuffer {
        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_WIDTH, INPUT_HEIGHT, true)
        
        val byteBuffer = ByteBuffer.allocateDirect(4 * INPUT_WIDTH * INPUT_HEIGHT * PIXEL_SIZE)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val intValues = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
        resizedBitmap.getPixels(intValues, 0, resizedBitmap.width, 0, 0, resizedBitmap.width, resizedBitmap.height)
        
        var pixel = 0
        for (i in 0 until INPUT_HEIGHT) {
            for (j in 0 until INPUT_WIDTH) {
                val value = intValues[pixel++]
                
                // Extract RGB values
                val r = (value shr 16 and 0xFF).toFloat()
                val g = (value shr 8 and 0xFF).toFloat()
                val b = (value and 0xFF).toFloat()
                
                // Apply specified normalization approach
                when (approach) {
                    1 -> { // [-1, 1] range
                        byteBuffer.putFloat((r - IMAGE_MEAN_1) / IMAGE_STD_1)
                        byteBuffer.putFloat((g - IMAGE_MEAN_1) / IMAGE_STD_1)
                        byteBuffer.putFloat((b - IMAGE_MEAN_1) / IMAGE_STD_1)
                    }
                    2 -> { // [0, 1] range
                        byteBuffer.putFloat((r - IMAGE_MEAN_2) / IMAGE_STD_2)
                        byteBuffer.putFloat((g - IMAGE_MEAN_2) / IMAGE_STD_2)
                        byteBuffer.putFloat((b - IMAGE_MEAN_2) / IMAGE_STD_2)
                    }
                    3 -> { // [0, 255] range
                        byteBuffer.putFloat(r)
                        byteBuffer.putFloat(g)
                        byteBuffer.putFloat(b)
                    }
                    4 -> { // ImageNet normalization
                        byteBuffer.putFloat((r / 255f - 0.485f) / 0.229f)
                        byteBuffer.putFloat((g / 255f - 0.456f) / 0.224f)
                        byteBuffer.putFloat((b / 255f - 0.406f) / 0.225f)
                    }
                }
            }
        }
        
        return byteBuffer
    }
    
    /**
     * Preprocess the input image for the model
     */
    private fun preprocessImage(bitmap: Bitmap): ByteBuffer {
        Log.d(TAG, "Preprocessing image: ${INPUT_WIDTH}x${INPUT_HEIGHT}")
        val resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_WIDTH, INPUT_HEIGHT, true)
        
        val byteBuffer = ByteBuffer.allocateDirect(4 * INPUT_WIDTH * INPUT_HEIGHT * PIXEL_SIZE)
        byteBuffer.order(ByteOrder.nativeOrder())
        
        val intValues = IntArray(INPUT_WIDTH * INPUT_HEIGHT)
        resizedBitmap.getPixels(intValues, 0, resizedBitmap.width, 0, 0, resizedBitmap.width, resizedBitmap.height)
        
        // Debug the first few pixels
        if (intValues.isNotEmpty()) {
            val pixelSample = intValues.sliceArray(0..4)
            Log.d(TAG, "First 5 pixels (ARGB): ${pixelSample.map { "0x${it.toUInt().toString(16)}" }}")
            
            // Also log the first few normalized values for debugging
            val firstPixel = intValues[0]
            val r = (firstPixel shr 16 and 0xFF).toFloat()
            val g = (firstPixel shr 8 and 0xFF).toFloat()
            val b = (firstPixel and 0xFF).toFloat()
            Log.d(TAG, "First pixel RGB: R=$r, G=$g, B=$b")
        }
        
        var pixel = 0
        for (i in 0 until INPUT_HEIGHT) {
            for (j in 0 until INPUT_WIDTH) {
                val value = intValues[pixel++]
                
                // Extract RGB values
                val r = (value shr 16 and 0xFF).toFloat()
                val g = (value shr 8 and 0xFF).toFloat()
                val b = (value and 0xFF).toFloat()
                
                // Apply selected normalization approach
                when (NORM_APPROACH) {
                    1 -> { // [-1, 1] range
                        byteBuffer.putFloat((r - IMAGE_MEAN_1) / IMAGE_STD_1)
                        byteBuffer.putFloat((g - IMAGE_MEAN_1) / IMAGE_STD_1)
                        byteBuffer.putFloat((b - IMAGE_MEAN_1) / IMAGE_STD_1)
                    }
                    2 -> { // [0, 1] range
                        byteBuffer.putFloat((r - IMAGE_MEAN_2) / IMAGE_STD_2)
                        byteBuffer.putFloat((g - IMAGE_MEAN_2) / IMAGE_STD_2)
                        byteBuffer.putFloat((b - IMAGE_MEAN_2) / IMAGE_STD_2)
                    }
                    3 -> { // [0, 255] range
                        byteBuffer.putFloat(r)
                        byteBuffer.putFloat(g)
                        byteBuffer.putFloat(b)
                    }
                    4 -> { // ImageNet normalization
                        byteBuffer.putFloat((r / 255f - 0.485f) / 0.229f)
                        byteBuffer.putFloat((g / 255f - 0.456f) / 0.224f)
                        byteBuffer.putFloat((b / 255f - 0.406f) / 0.225f)
                    }
                }
            }
        }
        
        // Debug: Show a few normalized values
        byteBuffer.rewind()
        val debugValues = FloatArray(9) // First 3 pixels
        for (i in debugValues.indices) {
            debugValues[i] = byteBuffer.float
        }
        Log.d(TAG, "First 3 normalized pixels: ${debugValues.contentToString()}")
        byteBuffer.rewind() // Reset position for inference
        
        return byteBuffer
    }
    
    /**
     * Run inference for classification models
     */
    private fun runClassificationInference(input: ByteBuffer): List<Classification> {
        val interpreter = this.interpreter ?: return emptyList()
        
        try {
            // Get output tensor shape
            val outputTensor = interpreter.getOutputTensor(0)
            val outputShape = outputTensor.shape()
            val outputSize = if (outputShape.size > 1) outputShape[1] else labels.size
            
            // Prepare output array with correct size
            val outputArray = Array(1) { FloatArray(outputSize) }
            
            // Run inference
            interpreter.run(input, outputArray)
            
            // Process results
            return processClassificationOutput(outputArray[0])
            
        } catch (e: Exception) {
            Log.e(TAG, "Error in classification inference", e)
            return emptyList()
        }
    }
    
    /**
     * Run inference for object detection models
     * Based on analysis: 4 outputs with shapes [1,10], [1,10,4], [1], [1,10]
     */
    private fun runObjectDetectionInference(input: ByteBuffer): List<Classification> {
        val interpreter = this.interpreter ?: return emptyList()
        
        try {
            // Prepare output arrays based on actual model structure (CORRECTED)
            // Output 0: [1, 10] - confidence scores (was incorrectly labeled as classes)
            val output0 = Array(1) { FloatArray(10) }
            // Output 1: [1, 10, 4] - bounding boxes
            val output1 = Array(1) { Array(10) { FloatArray(4) } }
            // Output 2: [1] - number of detections
            val output2 = FloatArray(1)
            // Output 3: [1, 10] - class IDs (was incorrectly labeled as scores)
            val output3 = Array(1) { FloatArray(10) }
            
            val outputMap = mapOf(
                0 to output0,  // confidence scores
                1 to output1,  // boxes
                2 to output2,  // num_detections
                3 to output3   // class IDs
            )
            
            // Run inference
            interpreter.runForMultipleInputsOutputs(arrayOf(input), outputMap)
            
            Log.d(TAG, "=== Object Detection Raw Results (CORRECTED MAPPING) ===")
            Log.d(TAG, "  Output 0 (confidence scores): ${output0[0].contentToString()}")
            Log.d(TAG, "  Output 2 (num_detections): ${output2[0]}")
            Log.d(TAG, "  Output 3 (class IDs): ${output3[0].contentToString()}")
            
            // Show ALL bounding boxes
            Log.d(TAG, "=== BOUNDING BOXES ANALYSIS ===")
            val numDetections = output2[0].toInt().coerceAtMost(10)
            for (i in 0 until numDetections) {
                val box = output1[0][i]
                val x1 = box[0]
                val y1 = box[1] 
                val x2 = box[2]
                val y2 = box[3]
                val width = x2 - x1
                val height = y2 - y1
                val centerX = (x1 + x2) / 2
                val centerY = (y1 + y2) / 2
                
                Log.d(TAG, "  Box $i: [x1=$x1, y1=$y1, x2=$x2, y2=$y2]")
                Log.d(TAG, "    -> Size: ${width}x${height}, Center: ($centerX, $centerY)")
                Log.d(TAG, "    -> Pixel coords (320x320): [${(x1*320).toInt()}, ${(y1*320).toInt()}, ${(x2*320).toInt()}, ${(y2*320).toInt()}]")
            }
            
            // Use the existing processObjectDetectionOutput function
            return processObjectDetectionOutput(outputMap)
            
        } catch (e: Exception) {
            Log.e(TAG, "Error in object detection inference", e)
            return emptyList()
        }
    }
    
    /**
     * Try adaptive inference when model type is unknown
     */
    private fun tryAdaptiveInference(input: ByteBuffer): List<Classification> {
        val interpreter = this.interpreter ?: return emptyList()
        
        Log.d(TAG, "Trying adaptive inference - attempting both approaches")
        
        // Try classification approach first
        try {
            Log.d(TAG, "Attempting classification inference...")
            val classificationResult = runClassificationInference(input)
            if (classificationResult.isNotEmpty()) {
                Log.d(TAG, "Classification approach succeeded with ${classificationResult.size} results")
                return classificationResult
            } else {
                Log.w(TAG, "Classification approach returned empty results, trying object detection")
            }
        } catch (classificationError: Exception) {
            Log.w(TAG, "Classification approach failed: ${classificationError.message}")
        }
        
        // Try object detection approach
        try {
            Log.d(TAG, "Attempting object detection inference...")
            val detectionResult = runObjectDetectionInference(input)
            if (detectionResult.isNotEmpty()) {
                Log.d(TAG, "Object detection approach succeeded with ${detectionResult.size} results")
                return detectionResult
            } else {
                Log.w(TAG, "Object detection approach returned empty results")
            }
        } catch (detectionError: Exception) {
            Log.e(TAG, "Object detection approach failed: ${detectionError.message}")
        }
        
        Log.e(TAG, "Both inference approaches failed or returned empty results")
        return emptyList()
    }
    
    /**
     * Process classification model output
     */
    private fun processClassificationOutput(output: FloatArray): List<Classification> {
        Log.d(TAG, "Raw model output: ${output.contentToString()}")
        
        val classifications = mutableListOf<Classification>()
        
        // Check if output values seem to be logits (need softmax) or probabilities
        val maxValue = output.maxOrNull() ?: 0f
        val minValue = output.minOrNull() ?: 0f
        Log.d(TAG, "Output range: min=$minValue, max=$maxValue")
        
        // Apply softmax if values seem to be logits
        val processedOutput = if (maxValue > 1.0f || minValue < 0f) {
            Log.d(TAG, "Applying softmax to output values")
            applySoftmax(output)
        } else {
            output
        }
        
        for (i in processedOutput.indices) {
            val confidence = processedOutput[i]
            
            // Use label if available, otherwise use traffic light class mapping
            val label = if (i < labels.size) {
                labels[i]
            } else {
                TRAFFIC_LIGHT_CLASSES[i] ?: "unknown_$i"
            }
            
            Log.d(TAG, "Class $i ($label): confidence = $confidence")
            classifications.add(Classification(label, confidence))
        }
        
        // Remove the MIN_CONFIDENCE filter temporarily to see all outputs
        val sortedResults = classifications
            .sortedByDescending { it.confidence }
            .take(MAX_RESULTS)
            
        Log.d(TAG, "Final classification results: ${sortedResults.map { "${it.label}=${it.confidence}" }}")
        
        return sortedResults
    }
    
    /**
     * Apply softmax function to convert logits to probabilities
     */
    private fun applySoftmax(input: FloatArray): FloatArray {
        val result = FloatArray(input.size)
        val maxValue = input.maxOrNull() ?: 0f
        
        // Subtract max for numerical stability
        val exps = input.map { kotlin.math.exp((it - maxValue).toDouble()).toFloat() }
        val sumExps = exps.sum()
        
        for (i in result.indices) {
            result[i] = exps[i] / sumExps
        }
        
        return result
    }
    
    /**
     * Process object detection model output
     * Specific to our model structure: Output 0=[1,10] classes, Output 1=[1,10,4] boxes, Output 2=[1] num_det, Output 3=[1,10] scores
     */
    private fun processObjectDetectionOutput(outputMap: Map<Int, Any>): List<Classification> {
        Log.d(TAG, "Processing object detection output...")
        val detectionResults = mutableListOf<Classification>()
        
        try {
            // Extract specific outputs based on our model analysis:
            // Output 0: [1, 10] - classes
            // Output 1: [1, 10, 4] - bounding boxes
            // Output 2: [1] - number of detections
            // Output 3: [1, 10] - scores
            
            val output0 = outputMap[0] as? Array<FloatArray>  // classes
            val output1 = outputMap[1] as? Array<Array<FloatArray>>  // bounding boxes
            val output2 = outputMap[2] as? FloatArray  // num_detections
            val output3 = outputMap[3] as? Array<FloatArray>  // scores
            
            // Get number of detections
            val numDetections = output2?.get(0)?.toInt()?.coerceAtMost(10) ?: 0
            Log.d(TAG, "Number of detections: $numDetections")
            
            if (numDetections == 0) {
                Log.d(TAG, "No detections found")
                return emptyList()
            }
            
            // Extract classes and scores from the first batch (CORRECTED MAPPING)
            val classes = output3?.get(0)  // class IDs - was swapped!
            val scores = output0?.get(0)   // confidence scores - was swapped!
            
            if (classes != null && scores != null) {
                Log.d(TAG, "=== DEBUG: Raw Model Outputs (CORRECTED) ===")
                Log.d(TAG, "Classes array (from output3): ${classes.contentToString()}")
                Log.d(TAG, "Scores array (from output0): ${scores.contentToString()}")
                Log.d(TAG, "Number of detections to process: $numDetections")
                Log.d(TAG, "Available labels: ${labels.joinToString(", ")}")
                Log.d(TAG, "Labels size: ${labels.size}")
                
                // Process each detection
                for (i in 0 until numDetections) {
                    val classId = classes[i].toInt()
                    val rawScore = scores[i]
                    
                    Log.d(TAG, "=== Detection $i ===")
                    Log.d(TAG, "  Raw classId: ${classes[i]} -> int: $classId")
                    Log.d(TAG, "  Raw score: $rawScore")
                    
                    // Only consider detections with significant scores
                    if (rawScore > 0.008f) {
                        // Normalize the score if it's not already in [0,1] range
                        val normalizedScore = when {
                            rawScore > 1.0f -> {
                                val sigmoid = 1.0f / (1.0f + kotlin.math.exp(-rawScore.toDouble())).toFloat()
                                Log.d(TAG, "  Applied sigmoid: $rawScore -> $sigmoid")
                                sigmoid
                            }
                            rawScore < 0.0f -> {
                                Log.d(TAG, "  Clamped negative score to 0")
                                0.0f
                            }
                            else -> {
                                Log.d(TAG, "  Score already normalized: $rawScore")
                                rawScore
                            }
                        }
                        
                        Log.d(TAG, "  Final normalized score: $normalizedScore")
                        Log.d(TAG, "  MIN_CONFIDENCE threshold: $MIN_CONFIDENCE")
                        
                        if (normalizedScore >= MIN_CONFIDENCE) {
                            val label = if (classId < labels.size && classId >= 0) {
                                labels[classId]
                            } else {
                                TRAFFIC_LIGHT_CLASSES[classId] ?: "unknown_$classId"
                            }
                            
                            // Get bounding box for this detection
                            val boundingBox = output1?.get(0)?.get(i)?.let { box ->
                                BoundingBox(box[0], box[1], box[2], box[3])
                            }
                            
                            Log.d(TAG, "  ✅ Valid detection: classId=$classId -> label='$label' with confidence $normalizedScore")
                            if (boundingBox != null) {
                                Log.d(TAG, "     Bounding box: [${boundingBox.x1}, ${boundingBox.y1}, ${boundingBox.x2}, ${boundingBox.y2}]")
                            }
                            detectionResults.add(Classification(label, normalizedScore, boundingBox))
                        } else {
                            Log.d(TAG, "  ❌ Detection below confidence threshold")
                        }
                    } else {
                        Log.d(TAG, "  ❌ Detection below raw score threshold (0.008f)")
                    }
                }
            }
            
        } catch (e: Exception) {
            Log.e(TAG, "Error processing object detection output", e)
        }
        
        // Analyze detection patterns
        Log.d(TAG, "=== DETECTION PATTERN ANALYSIS ===")
        val detectionCounts = detectionResults.groupBy { it.label }.mapValues { it.value.size }
        val detectionAvgConfidence = detectionResults.groupBy { it.label }.mapValues { 
            it.value.map { det -> det.confidence }.average().toFloat() 
        }
        
        detectionCounts.forEach { (label, count) ->
            val avgConf = detectionAvgConfidence[label] ?: 0f
            Log.d(TAG, "  $label: $count detections, avg confidence: $avgConf")
        }
        
        // Group by label and take the highest confidence for each class
        val groupedResults = detectionResults
            .groupBy { it.label }
            .mapValues { (_, classifications) -> 
                classifications.maxByOrNull { it.confidence }!! 
            }
            .values
            .sortedByDescending { it.confidence }
        
        Log.d(TAG, "Grouped results by class: ${groupedResults.map { "${it.label}=${it.confidence}" }}")
        
        // Intelligent filtering: If we have multiple classes, prefer the one with most detections + highest confidence
        val finalResults = if (groupedResults.isNotEmpty()) {
            val topResult = groupedResults.first()
            val topLabel = topResult.label
            val topCount = detectionCounts[topLabel] ?: 0
            
            // Check if there's a class with significantly more detections
            val alternativeResult = detectionCounts.maxByOrNull { it.value }
            if (alternativeResult != null && alternativeResult.key != topLabel && alternativeResult.value > topCount + 2) {
                Log.d(TAG, "  🔄 Switching to ${alternativeResult.key} (more detections: ${alternativeResult.value} vs $topCount)")
                val alternativeClassification = groupedResults.find { it.label == alternativeResult.key }
                if (alternativeClassification != null) {
                    listOf(alternativeClassification)
                } else {
                    listOf(topResult)
                }
            } else {
                listOf(topResult) // Return only the top detection
            }
        } else {
            emptyList()
        }
            
        Log.d(TAG, "Final detection results: ${finalResults.map { "${it.label}=${it.confidence}" }}")
        return finalResults
    }
    
    /**
     * Load the TFLite model from assets
     */
    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(MODEL_FILE)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }
    
    /**
     * Load labels from assets
     * Handles both formats: simple list and ID|label format
     */
    private fun loadLabels(): List<String> {
        return try {
            val labelLines = context.assets.open(LABELS_FILE).bufferedReader().useLines { lines ->
                lines.map { it.trim() }.filter { it.isNotEmpty() }.toList()
            }
            
            // Check if labels use ID|label format
            if (labelLines.isNotEmpty() && labelLines[0].contains("|")) {
                Log.d(TAG, "Detected ID|label format in labels file")
                val labelMap = mutableMapOf<Int, String>()
                
                labelLines.forEach { line ->
                    val parts = line.split("|", limit = 2)
                    if (parts.size == 2) {
                        val id = parts[0].toIntOrNull()
                        val label = parts[1].trim()
                        if (id != null) {
                            labelMap[id] = label
                            Log.d(TAG, "  Loaded label: ID $id -> '$label'")
                        }
                    }
                }
                
                // Convert to list format, handling gaps
                val maxId = labelMap.keys.maxOrNull() ?: 0
                val labelsList = mutableListOf<String>()
                for (i in 0..maxId) {
                    labelsList.add(labelMap[i] ?: "unknown_$i")
                }
                
                Log.d(TAG, "Final labels array: ${labelsList.joinToString(", ")}")
                labelsList
            } else {
                // Simple format - each line is a label
                Log.d(TAG, "Using simple label format")
                labelLines
            }
        } catch (e: IOException) {
            Log.e(TAG, "Error loading labels", e)
            listOf("unknown", "red", "yellow", "green", "off", "wait_on") // 0-based fallback
        }
    }
    
    /**
     * Clean up resources
     */
    fun close() {
        interpreter?.close()
        interpreter = null
        isModelReady = false
    }
    
    /**
     * Check if the model is ready for inference
     */
    fun isReady(): Boolean = isModelReady
    
    /**
     * Get description of the current normalization approach
     */
    private fun getNormalizationDescription(): String {
        return getNormalizationDescription(NORM_APPROACH)
    }
    
    /**
     * Get description of a specific normalization approach
     */
    private fun getNormalizationDescription(approach: Int): String {
        return when (approach) {
            1 -> "[-1, 1] range (mean=127.5, std=127.5)"
            2 -> "[0, 1] range (mean=0, std=255)"
            3 -> "[0, 255] range - no normalization"
            4 -> "ImageNet normalization (per-channel mean/std)"
            else -> "Unknown approach"
        }
    }
}
