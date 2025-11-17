package com.example.stoplightdetection.data

/**
 * Represents a bounding box in normalized coordinates (0.0 to 1.0)
 */
data class BoundingBox(
    val x1: Float,
    val y1: Float, 
    val x2: Float,
    val y2: Float
) {
    val width: Float get() = x2 - x1
    val height: Float get() = y2 - y1
    val centerX: Float get() = (x1 + x2) / 2
    val centerY: Float get() = (y1 + y2) / 2
    
    /**
     * Convert to pixel coordinates for a given image size
     */
    fun toPixelCoords(imageWidth: Int, imageHeight: Int): BoundingBox {
        return BoundingBox(
            x1 * imageWidth,
            y1 * imageHeight,
            x2 * imageWidth, 
            y2 * imageHeight
        )
    }
}

/**
 * Represents a single classification result with label, confidence score, and optional bounding box
 */
data class Classification(
    val label: String,
    val confidence: Float,
    val boundingBox: BoundingBox? = null
)

/**
 * Represents the complete classification result for an image
 */
data class ClassificationResult(
    val classifications: List<Classification>,
    val processingTime: Long = 0L
) {
    /**
     * Gets the top prediction (highest confidence)
     */
    val topPrediction: Classification?
        get() = classifications.maxByOrNull { it.confidence }

    /**
     * Gets the predicted traffic light state as a readable string
     */
    val predictedState: String
        get() = topPrediction?.label ?: "Unknown"

    /**
     * Gets the confidence percentage as a formatted string
     */
    val confidencePercentage: String
        get() = topPrediction?.let { "${(it.confidence * 100).toInt()}%" } ?: "0%"
}

/**
 * Represents the current state of the ML model
 */
sealed class ModelState {
    object Loading : ModelState()
    object Ready : ModelState()
    data class Error(val message: String) : ModelState()
}
