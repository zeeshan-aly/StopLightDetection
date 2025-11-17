package com.example.stoplightdetection.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.stoplightdetection.data.ClassificationResult
import com.example.stoplightdetection.data.ModelState
import com.example.stoplightdetection.ml.TrafficLightClassifier
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

/**
 * ViewModel for managing traffic light detection state and operations
 */
class TrafficLightViewModel(application: Application) : AndroidViewModel(application) {
    
    private val classifier = TrafficLightClassifier(application)
    
    // UI State
    private val _modelState = MutableStateFlow<ModelState>(ModelState.Loading)
    val modelState: StateFlow<ModelState> = _modelState.asStateFlow()
    
    private val _classificationResult = MutableStateFlow<ClassificationResult?>(null)
    val classificationResult: StateFlow<ClassificationResult?> = _classificationResult.asStateFlow()
    
    private val _isProcessing = MutableStateFlow(false)
    val isProcessing: StateFlow<Boolean> = _isProcessing.asStateFlow()
    
    private val _currentImageResourceId = MutableStateFlow<Int?>(null)
    val currentImageResourceId: StateFlow<Int?> = _currentImageResourceId.asStateFlow()
    
    // Gallery image state
    private val _currentImageUri = MutableStateFlow<Uri?>(null)
    val currentImageUri: StateFlow<Uri?> = _currentImageUri.asStateFlow()
    
    init {
        initializeModel()
    }
    
    /**
     * Initialize the TensorFlow Lite model
     */
    private fun initializeModel() {
        viewModelScope.launch {
            _modelState.value = ModelState.Loading
            
            val success = classifier.initialize()
            _modelState.value = if (success) {
                ModelState.Ready
            } else {
                ModelState.Error("Failed to initialize model. Please check if model.tflite and labels.txt are in the assets folder.")
            }
        }
    }
    
    /**
     * Classify an image from drawable resources
     */
    fun classifyImage(resourceId: Int) {
        if (_modelState.value !is ModelState.Ready) {
            return
        }
        
        viewModelScope.launch {
            _isProcessing.value = true
            _currentImageResourceId.value = resourceId
            
            try {
                val result = classifier.classifyImage(resourceId)
                _classificationResult.value = result
            } catch (e: Exception) {
                _classificationResult.value = ClassificationResult(emptyList())
            } finally {
                _isProcessing.value = false
            }
        }
    }
    
    /**
     * Classify an image from URI (gallery image)
     */
    fun classifyImageFromUri(uri: Uri) {
        if (_modelState.value !is ModelState.Ready) {
            return
        }
        
        viewModelScope.launch {
            _isProcessing.value = true
            _currentImageResourceId.value = null
            _currentImageUri.value = uri
            
            try {
                val result = classifier.classifyImageFromUri(uri)
                _classificationResult.value = result
            } catch (e: Exception) {
                _classificationResult.value = ClassificationResult(emptyList())
            } finally {
                _isProcessing.value = false
            }
        }
    }
    
    /**
     * Classify a bitmap image
     */
    fun classifyBitmap(bitmap: Bitmap) {
        if (_modelState.value !is ModelState.Ready) {
            return
        }
        
        viewModelScope.launch {
            _isProcessing.value = true
            _currentImageResourceId.value = null
            _currentImageUri.value = null
            
            try {
                val result = classifier.classifyBitmap(bitmap)
                _classificationResult.value = result
            } catch (e: Exception) {
                _classificationResult.value = ClassificationResult(emptyList())
            } finally {
                _isProcessing.value = false
            }
        }
    }
    
    /**
     * Clear the current classification result
     */
    fun clearResult() {
        _classificationResult.value = null
        _currentImageResourceId.value = null
        _currentImageUri.value = null
    }
    
    /**
     * Retry model initialization
     */
    fun retryInitialization() {
        initializeModel()
    }
    
    override fun onCleared() {
        super.onCleared()
        classifier.close()
    }
}
