package com.example.stoplightdetection.ui.screens

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import android.net.Uri
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.stoplightdetection.R
import com.example.stoplightdetection.data.Classification
import com.example.stoplightdetection.data.ClassificationResult
import com.example.stoplightdetection.data.ModelState
import com.example.stoplightdetection.ui.TrafficLightViewModel
import com.example.stoplightdetection.ui.theme.StopLightDetectionTheme
import com.example.stoplightdetection.ui.components.ImagePicker
import coil.compose.AsyncImage

/**
 * Main screen for traffic light detection
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TrafficLightScreen(
    viewModel: TrafficLightViewModel,
    modifier: Modifier = Modifier
) {
    val modelState by viewModel.modelState.collectAsStateWithLifecycle()
    val classificationResult by viewModel.classificationResult.collectAsStateWithLifecycle()
    val isProcessing by viewModel.isProcessing.collectAsStateWithLifecycle()
    val currentImageResourceId by viewModel.currentImageResourceId.collectAsStateWithLifecycle()
    val currentImageUri by viewModel.currentImageUri.collectAsStateWithLifecycle()

    Column(
        modifier = modifier
            .fillMaxSize()
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(16.dp)
    ) {
        // Header
        Text(
            text = "Traffic Light Detection",
            style = MaterialTheme.typography.headlineMedium,
            fontWeight = FontWeight.Bold,
            textAlign = TextAlign.Center
        )
        
        HorizontalDivider()
        
        // Model Status
        ModelStatusCard(modelState = modelState, onRetry = { viewModel.retryInitialization() })
        
        if (modelState is ModelState.Ready) {
            // Image Selection
            ImageSelectionSection(
                onPresetImageSelected = { resourceId -> viewModel.classifyImage(resourceId) },
                onGalleryImageSelected = { uri -> viewModel.classifyImageFromUri(uri) },
                isProcessing = isProcessing
            )
            
            // Current Image Display
            if (currentImageResourceId != null) {
                ImageDisplayCard(resourceId = currentImageResourceId!!)
            } else if (currentImageUri != null) {
                ImageDisplayCard(uri = currentImageUri!!)
            }
            
            // Classification Results
            if (isProcessing) {
                ProcessingIndicator()
            } else {
                classificationResult?.let { result ->
                    ClassificationResultCard(result = result)
                }
            }
            
            // Clear Button
            if (classificationResult != null) {
                Button(
                    onClick = { viewModel.clearResult() },
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text("Clear Results")
                }
            }
        }
    }
}

@Composable
private fun ModelStatusCard(
    modelState: ModelState,
    onRetry: () -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = when (modelState) {
                is ModelState.Loading -> MaterialTheme.colorScheme.surfaceVariant
                is ModelState.Ready -> Color(0xFF4CAF50).copy(alpha = 0.1f)
                is ModelState.Error -> Color(0xFFF44336).copy(alpha = 0.1f)
            }
        )
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            when (modelState) {
                is ModelState.Loading -> {
                    CircularProgressIndicator(modifier = Modifier.size(24.dp))
                    Spacer(modifier = Modifier.height(8.dp))
                    Text("Loading model...", style = MaterialTheme.typography.bodyMedium)
                }
                is ModelState.Ready -> {
                    Text(
                        "✓ Model Ready",
                        color = Color(0xFF4CAF50),
                        fontWeight = FontWeight.Bold,
                        style = MaterialTheme.typography.bodyLarge
                    )
                }
                is ModelState.Error -> {
                    Text(
                        "❌ Model Error",
                        color = Color(0xFFF44336),
                        fontWeight = FontWeight.Bold,
                        style = MaterialTheme.typography.bodyLarge
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                    Text(
                        modelState.message,
                        style = MaterialTheme.typography.bodySmall,
                        textAlign = TextAlign.Center
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                    Button(onClick = onRetry) {
                        Text("Retry")
                    }
                }
            }
        }
    }
}

@Composable
private fun ImageSelectionSection(
    onPresetImageSelected: (Int) -> Unit,
    onGalleryImageSelected: (Uri) -> Unit,
    isProcessing: Boolean
) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(16.dp)
        ) {
            Text(
                "Select an Image to Classify",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            
            // Gallery picker button
            ImagePicker(
                onImageSelected = onGalleryImageSelected,
                enabled = !isProcessing,
                modifier = Modifier.fillMaxWidth()
            )
            
            // Divider with "OR" text
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                HorizontalDivider(modifier = Modifier.weight(1f))
                Text(
                    text = " OR ",
                    style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(horizontal = 8.dp)
                )
                HorizontalDivider(modifier = Modifier.weight(1f))
            }
            
            // Preset images section
            Text(
                "Use Sample Images:",
                style = MaterialTheme.typography.bodyMedium
            )
            
            val trafficLightImages = listOf(
                R.drawable.red_light to "Red Light",
                R.drawable.yellow_light to "Yellow Light", 
                R.drawable.green_light to "Green Light"
            )
            
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                contentPadding = PaddingValues(horizontal = 8.dp)
            ) {
                items(trafficLightImages) { (resourceId, label) ->
                    ImageButton(
                        resourceId = resourceId,
                        label = label,
                        onClick = { onPresetImageSelected(resourceId) },
                        enabled = !isProcessing
                    )
                }
            }
        }
    }
}

@Composable
private fun ImageButton(
    resourceId: Int,
    label: String,
    onClick: () -> Unit,
    enabled: Boolean
) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        modifier = Modifier.width(100.dp)
    ) {
        ElevatedButton(
            onClick = onClick,
            enabled = enabled,
            modifier = Modifier.size(80.dp),
            contentPadding = PaddingValues(4.dp)
        ) {
            Image(
                painter = painterResource(id = resourceId),
                contentDescription = label,
                modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Fit
            )
        }
        Text(
            text = label,
            style = MaterialTheme.typography.labelSmall,
            textAlign = TextAlign.Center,
            maxLines = 2
        )
    }
}

@Composable
private fun ImageDisplayCard(resourceId: Int) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                "Selected Image:",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            Spacer(modifier = Modifier.height(12.dp))
            
            Image(
                painter = painterResource(id = resourceId),
                contentDescription = "Selected traffic light",
                modifier = Modifier
                    .size(200.dp)
                    .clip(RoundedCornerShape(8.dp)),
                contentScale = ContentScale.Fit
            )
        }
    }
}

@Composable
private fun ImageDisplayCard(uri: Uri) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                "Selected Image:",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            Spacer(modifier = Modifier.height(12.dp))
            
            AsyncImage(
                model = uri,
                contentDescription = "Selected traffic light from gallery",
                modifier = Modifier
                    .size(200.dp)
                    .clip(RoundedCornerShape(8.dp)),
                contentScale = ContentScale.Fit
            )
        }
    }
}

@Composable
private fun ProcessingIndicator() {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(16.dp),
            horizontalArrangement = Arrangement.Center,
            verticalAlignment = Alignment.CenterVertically
        ) {
            CircularProgressIndicator(modifier = Modifier.size(24.dp))
            Spacer(modifier = Modifier.width(12.dp))
            Text(
                "Classifying image...",
                style = MaterialTheme.typography.bodyMedium
            )
        }
    }
}

@Composable
private fun ClassificationResultCard(result: ClassificationResult) {
    Card(modifier = Modifier.fillMaxWidth()) {
        Column(modifier = Modifier.padding(16.dp)) {
            Text(
                "Classification Results:",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.Bold
            )
            Spacer(modifier = Modifier.height(12.dp))
            
            if (result.classifications.isNotEmpty()) {
                // Top prediction highlight
                result.topPrediction?.let { prediction ->
                    Card(
                        modifier = Modifier.fillMaxWidth(),
                        colors = CardDefaults.cardColors(
                            containerColor = getColorForPrediction(prediction.label)
                        )
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text(
                                prediction.label,
                                style = MaterialTheme.typography.titleLarge,
                                fontWeight = FontWeight.Bold,
                                color = Color.White
                            )
                            Text(
                                "${(prediction.confidence * 100).toInt()}% Confidence",
                                style = MaterialTheme.typography.bodyMedium,
                                color = Color.White.copy(alpha = 0.9f)
                            )
                        }
                    }
                }
                
                Spacer(modifier = Modifier.height(12.dp))
                
                // All predictions
                Text(
                    "All Predictions:",
                    style = MaterialTheme.typography.bodyMedium,
                    fontWeight = FontWeight.Bold
                )
                Spacer(modifier = Modifier.height(8.dp))
                
                result.classifications.forEach { classification ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 4.dp),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            classification.label,
                            style = MaterialTheme.typography.bodyMedium
                        )
                        Text(
                            "${(classification.confidence * 100).toInt()}%",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Bold
                        )
                    }
                }
                
                Spacer(modifier = Modifier.height(8.dp))
                Text(
                    "Processing Time: ${result.processingTime}ms",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            } else {
                Text(
                    "No classification results available.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}

@Composable
private fun getColorForPrediction(label: String): Color {
    return when (label.lowercase()) {
        "red light", "red" -> Color(0xFFF44336)
        "yellow light", "yellow" -> Color(0xFFFF9800)
        "green light", "green" -> Color(0xFF4CAF50)
        "off" -> Color(0xFF757575)
        "wait_on" -> Color(0xFF2196F3)
        else -> MaterialTheme.colorScheme.primary
    }
}

@Preview(showBackground = true)
@Composable
private fun ClassificationResultPreview() {
    StopLightDetectionTheme {
        ClassificationResultCard(
            result = ClassificationResult(
                classifications = listOf(
                    Classification("Red Light", 0.85f),
                    Classification("Yellow Light", 0.10f),
                    Classification("Green Light", 0.05f)
                ),
                processingTime = 150L
            )
        )
    }
}
