package com.example.stoplightdetection.utils

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.IOException

/**
 * Utility functions for image processing and manipulation
 */
object ImageUtils {
    
    /**
     * Convert URI to Bitmap safely
     * @param context Android context
     * @param uri Image URI from gallery
     * @return Bitmap or null if failed
     */
    suspend fun uriToBitmap(context: Context, uri: Uri): Bitmap? = withContext(Dispatchers.IO) {
        try {
            context.contentResolver.openInputStream(uri)?.use { inputStream ->
                BitmapFactory.decodeStream(inputStream)
            }
        } catch (e: IOException) {
            e.printStackTrace()
            null
        } catch (e: SecurityException) {
            e.printStackTrace()
            null
        }
    }
    
    /**
     * Resize bitmap while maintaining aspect ratio
     * @param bitmap Original bitmap
     * @param maxSize Maximum size for both width and height
     * @return Resized bitmap
     */
    fun resizeBitmap(bitmap: Bitmap, maxSize: Int): Bitmap {
        val width = bitmap.width
        val height = bitmap.height
        
        if (width <= maxSize && height <= maxSize) {
            return bitmap
        }
        
        val aspectRatio = width.toFloat() / height.toFloat()
        val newWidth: Int
        val newHeight: Int
        
        if (width > height) {
            newWidth = maxSize
            newHeight = (maxSize / aspectRatio).toInt()
        } else {
            newHeight = maxSize
            newWidth = (maxSize * aspectRatio).toInt()
        }
        
        return Bitmap.createScaledBitmap(bitmap, newWidth, newHeight, true)
    }
    
    /**
     * Create a scaled bitmap optimized for ML model input
     * @param bitmap Original bitmap
     * @param inputSize Target size for ML model (e.g., 224x224)
     * @return Bitmap scaled to exact model input size
     */
    fun createModelInputBitmap(bitmap: Bitmap, inputSize: Int): Bitmap {
        return Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
    }
    
    /**
     * Check if the bitmap is valid for processing
     * @param bitmap Bitmap to validate
     * @return true if bitmap is valid for processing
     */
    fun isValidBitmap(bitmap: Bitmap?): Boolean {
        return bitmap != null && !bitmap.isRecycled && bitmap.width > 0 && bitmap.height > 0
    }
    
    /**
     * Get bitmap size in bytes (approximate)
     * @param bitmap Bitmap to measure
     * @return Size in bytes
     */
    fun getBitmapSize(bitmap: Bitmap): Int {
        return bitmap.allocationByteCount
    }
    
    /**
     * Safe bitmap recycling
     * @param bitmap Bitmap to recycle
     */
    fun recycleBitmap(bitmap: Bitmap?) {
        if (bitmap != null && !bitmap.isRecycled) {
            bitmap.recycle()
        }
    }
}
