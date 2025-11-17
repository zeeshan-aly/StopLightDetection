package com.example.stoplightdetection.ml

import android.content.Context
import android.util.Log
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Utility class for debugging TensorFlow Lite model issues
 * Helps identify tensor size mismatches and model structure problems
 */
object ModelDebugUtil {
    
    private const val TAG = "ModelDebugUtil"
    private const val MODEL_FILE = "stoplight.tflite"
    
    /**
     * Comprehensive model analysis and debugging
     */
    fun analyzeModel(context: Context): ModelAnalysisResult {
        return try {
            val modelBuffer = loadModelFile(context)
            val interpreter = Interpreter(modelBuffer)
            
            val inputDetails = analyzeInputTensors(interpreter)
            val outputDetails = analyzeOutputTensors(interpreter)
            val modelType = determineModelType(interpreter)
            
            interpreter.close()
            
            ModelAnalysisResult(
                success = true,
                modelType = modelType,
                inputDetails = inputDetails,
                outputDetails = outputDetails,
                errorMessage = null
            )
            
        } catch (e: Exception) {
            Log.e(TAG, "Error analyzing model", e)
            ModelAnalysisResult(
                success = false,
                modelType = "Unknown",
                inputDetails = emptyList(),
                outputDetails = emptyList(),
                errorMessage = e.message ?: "Unknown error"
            )
        }
    }
    
    /**
     * Analyze input tensor specifications
     */
    private fun analyzeInputTensors(interpreter: Interpreter): List<TensorDetails> {
        val details = mutableListOf<TensorDetails>()
        
        try {
            for (i in 0 until interpreter.inputTensorCount) {
                val tensor = interpreter.getInputTensor(i)
                details.add(
                    TensorDetails(
                        index = i,
                        name = tensor.name(),
                        shape = tensor.shape().toList(),
                        dataType = tensor.dataType().toString(),
                        quantizationParams = try {
                            "scale=${tensor.quantizationParams().scale}, zeroPoint=${tensor.quantizationParams().zeroPoint}"
                        } catch (e: Exception) {
                            "None"
                        }
                    )
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error analyzing input tensors", e)
        }
        
        return details
    }
    
    /**
     * Analyze output tensor specifications
     */
    private fun analyzeOutputTensors(interpreter: Interpreter): List<TensorDetails> {
        val details = mutableListOf<TensorDetails>()
        
        try {
            for (i in 0 until interpreter.outputTensorCount) {
                val tensor = interpreter.getOutputTensor(i)
                details.add(
                    TensorDetails(
                        index = i,
                        name = tensor.name(),
                        shape = tensor.shape().toList(),
                        dataType = tensor.dataType().toString(),
                        quantizationParams = try {
                            "scale=${tensor.quantizationParams().scale}, zeroPoint=${tensor.quantizationParams().zeroPoint}"
                        } catch (e: Exception) {
                            "None"
                        }
                    )
                )
            }
        } catch (e: Exception) {
            Log.e(TAG, "Error analyzing output tensors", e)
        }
        
        return details
    }
    
    /**
     * Determine model type based on output structure
     */
    private fun determineModelType(interpreter: Interpreter): String {
        return try {
            val outputCount = interpreter.outputTensorCount
            when {
                outputCount == 1 -> {
                    val outputTensor = interpreter.getOutputTensor(0)
                    val shape = outputTensor.shape()
                    if (shape.size == 2 && shape[1] <= 10) {
                        "Classification (${shape[1]} classes)"
                    } else {
                        "Classification (unknown structure)"
                    }
                }
                outputCount >= 3 -> {
                    "Object Detection (${outputCount} outputs)"
                }
                else -> {
                    "Unknown (${outputCount} outputs)"
                }
            }
        } catch (e: Exception) {
            "Error determining type: ${e.message}"
        }
    }
    
    /**
     * Load the TFLite model from assets
     */
    private fun loadModelFile(context: Context): MappedByteBuffer {
        val fileDescriptor = context.assets.openFd(MODEL_FILE)
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val fileChannel = inputStream.channel
        val startOffset = fileDescriptor.startOffset
        val declaredLength = fileDescriptor.declaredLength
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength)
    }
    
    /**
     * Generate a detailed report of the analysis
     */
    fun generateReport(result: ModelAnalysisResult): String {
        return buildString {
            appendLine("=== TRAFFIC LIGHT MODEL ANALYSIS ===")
            appendLine()
            
            if (result.success) {
                appendLine("✅ Model loaded successfully")
                appendLine("Model type: ${result.modelType}")
                appendLine()
                
                appendLine("INPUT TENSORS:")
                result.inputDetails.forEach { detail ->
                    appendLine("  Tensor ${detail.index}:")
                    appendLine("    Name: ${detail.name}")
                    appendLine("    Shape: ${detail.shape}")
                    appendLine("    Type: ${detail.dataType}")
                    appendLine("    Quantization: ${detail.quantizationParams}")
                    appendLine()
                }
                
                appendLine("OUTPUT TENSORS:")
                result.outputDetails.forEach { detail ->
                    appendLine("  Tensor ${detail.index}:")
                    appendLine("    Name: ${detail.name}")
                    appendLine("    Shape: ${detail.shape}")
                    appendLine("    Type: ${detail.dataType}")
                    appendLine("    Quantization: ${detail.quantizationParams}")
                    appendLine()
                }
                
                // Generate recommendations
                appendLine("RECOMMENDATIONS:")
                result.inputDetails.firstOrNull()?.let { inputDetail ->
                    val shape = inputDetail.shape
                    if (shape.size == 4) {
                        val height = shape[1]
                        val width = shape[2]
                        val channels = shape[3]
                        
                        appendLine("  • Set INPUT_WIDTH = $width")
                        appendLine("  • Set INPUT_HEIGHT = $height")
                        appendLine("  • Expected channels: $channels")
                        
                        if (width != 320 || height != 320) {
                            appendLine("  ⚠️  TENSOR SIZE MISMATCH DETECTED!")
                            appendLine("     Model expects: ${width}x${height}")
                            appendLine("     Current code uses: 320x320")
                        } else {
                            appendLine("  ✅ Input size matches current implementation")
                        }
                    }
                }
                
                if (result.modelType.contains("Classification")) {
                    appendLine("  • Use classification inference path")
                    appendLine("  • Expected output: class probabilities")
                } else if (result.modelType.contains("Object Detection")) {
                    appendLine("  • Use object detection inference path")
                    appendLine("  • Expected outputs: boxes, classes, scores")
                }
                
            } else {
                appendLine("❌ Model analysis failed")
                appendLine("Error: ${result.errorMessage}")
                appendLine()
                appendLine("COMMON ISSUES:")
                appendLine("  • Model file is corrupted")
                appendLine("  • Incompatible TensorFlow Lite version")
                appendLine("  • Missing model file in assets")
            }
        }
    }
}

/**
 * Data class representing the result of model analysis
 */
data class ModelAnalysisResult(
    val success: Boolean,
    val modelType: String,
    val inputDetails: List<TensorDetails>,
    val outputDetails: List<TensorDetails>,
    val errorMessage: String?
)

/**
 * Data class representing tensor details
 */
data class TensorDetails(
    val index: Int,
    val name: String,
    val shape: List<Int>,
    val dataType: String,
    val quantizationParams: String
)
