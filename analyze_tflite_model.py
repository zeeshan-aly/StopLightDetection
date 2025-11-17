#!/usr/bin/env python3
"""
Comprehensive TensorFlow Lite Model Analysis Script
Analyzes the stoplight.tflite model to understand its exact structure and requirements
"""

import os
import sys

def analyze_with_tflite():
    """Analyze using TensorFlow Lite"""
    try:
        import tensorflow as tf
        print("✅ Using TensorFlow Lite for analysis")
        
        model_path = r'app\src\main\assets\stoplight.tflite'
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found at: {model_path}")
            return False
            
        print(f"📂 Model file size: {os.path.getsize(model_path) / (1024*1024):.2f} MB")
        
        # Load the model
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        
        print("\n" + "="*60)
        print("🔍 DETAILED MODEL ANALYSIS")
        print("="*60)
        
        # Input Analysis
        input_details = interpreter.get_input_details()
        print(f"\n📥 INPUT TENSORS ({len(input_details)} total):")
        for i, detail in enumerate(input_details):
            print(f"  Input {i}:")
            print(f"    • Name: {detail['name']}")
            print(f"    • Shape: {detail['shape']}")
            print(f"    • Data Type: {detail['dtype']}")
            print(f"    • Quantization: scale={detail['quantization_parameters'].get('scales', 'None')}, zero_point={detail['quantization_parameters'].get('zero_points', 'None')}")
        
        # Output Analysis  
        output_details = interpreter.get_output_details()
        print(f"\n📤 OUTPUT TENSORS ({len(output_details)} total):")
        for i, detail in enumerate(output_details):
            print(f"  Output {i}:")
            print(f"    • Name: {detail['name']}")
            print(f"    • Shape: {detail['shape']}")
            print(f"    • Data Type: {detail['dtype']}")
            print(f"    • Quantization: scale={detail['quantization_parameters'].get('scales', 'None')}, zero_point={detail['quantization_parameters'].get('zero_points', 'None')}")
        
        # Model Type Detection
        print(f"\n🤖 MODEL TYPE ANALYSIS:")
        if len(output_details) == 1:
            output_shape = output_details[0]['shape']
            if len(output_shape) == 2:
                num_classes = output_shape[1]
                print(f"  • Type: CLASSIFICATION MODEL")
                print(f"  • Number of classes: {num_classes}")
                print(f"  • Output format: Probabilities/Logits for each class")
            else:
                print(f"  • Type: CLASSIFICATION (unusual shape: {output_shape})")
        elif len(output_details) >= 3:
            print(f"  • Type: OBJECT DETECTION MODEL")
            print(f"  • Multiple outputs suggest: boxes, classes, scores")
            for i, detail in enumerate(output_details):
                shape = detail['shape']
                if len(shape) == 3 and shape[2] == 4:
                    print(f"    - Output {i}: Bounding boxes {shape}")
                elif len(shape) == 2:
                    print(f"    - Output {i}: Classes or scores {shape}")
        else:
            print(f"  • Type: UNKNOWN ({len(output_details)} outputs)")
        
        # Expected Input Range Analysis
        print(f"\n📊 INPUT PREPROCESSING RECOMMENDATIONS:")
        input_shape = input_details[0]['shape']
        if len(input_shape) == 4:
            _, height, width, channels = input_shape
            print(f"  • Required input size: {width}×{height}×{channels}")
            print(f"  • Current Android code uses: 320×320×3")
            
            if width != 320 or height != 320:
                print(f"  ⚠️  SIZE MISMATCH DETECTED!")
                print(f"     Model expects: {width}×{height}")
                print(f"     Android uses: 320×320")
            else:
                print(f"  ✅ Input size matches Android code")
        
        # Check for quantization
        if input_details[0]['dtype'] == 'uint8':
            print(f"  • Input type: QUANTIZED (uint8)")
            print(f"  • Preprocessing: Use integer values [0-255]")
            print(f"  • Recommended NORM_APPROACH: 3 (no normalization)")
        else:
            print(f"  • Input type: FLOAT32")
            print(f"  • Preprocessing: Use normalized float values")
            print(f"  • Try NORM_APPROACH: 1 ([-1,1]) or 2 ([0,1])")
        
        return True
        
    except ImportError:
        print("❌ TensorFlow not available")
        return False
    except Exception as e:
        print(f"❌ Error analyzing with TensorFlow: {e}")
        return False

def analyze_with_hexdump():
    """Basic analysis using file inspection"""
    print("\n🔍 BASIC FILE ANALYSIS")
    print("="*40)
    
    model_path = r'app\src\main\assets\stoplight.tflite'
    
    try:
        with open(model_path, 'rb') as f:
            # Read first 1024 bytes to look for metadata
            header = f.read(1024)
            
        print(f"📂 File size: {os.path.getsize(model_path)} bytes")
        print(f"🔤 File starts with: {header[:50]}")
        
        # Look for common strings in TFLite models
        header_str = header.decode('latin-1', errors='ignore')
        
        if 'TFL3' in header_str:
            print("✅ Valid TensorFlow Lite model (TFL3 signature found)")
        else:
            print("⚠️  TFL3 signature not found - might be older format")
            
        # Try to find dimension hints
        import re
        numbers = re.findall(r'\d+', header_str)
        likely_dimensions = [int(n) for n in numbers if 50 <= int(n) <= 1000]
        if likely_dimensions:
            print(f"🔢 Possible dimensions found: {likely_dimensions}")
        
    except Exception as e:
        print(f"❌ Error in basic analysis: {e}")

def analyze_labels():
    """Analyze the labels file"""
    print("\n🏷️  LABELS ANALYSIS")
    print("="*30)
    
    labels_path = r'app\src\main\assets\labels.txt'
    
    try:
        with open(labels_path, 'r') as f:
            lines = f.readlines()
        
        print(f"📝 Labels file content:")
        for i, line in enumerate(lines):
            print(f"  Line {i}: '{line.strip()}'")
        
        # Check if labels are indexed
        if lines and any(line.strip().startswith(('0', '1', '2', '3', '4', '5')) for line in lines):
            print("\n⚠️  INDEXING ISSUE DETECTED!")
            print("   Labels appear to use 1-based indexing:")
            for line in lines:
                parts = line.strip().split('|') if '|' in line else [line.strip()]
                if len(parts) == 2:
                    print(f"     Index {parts[0]} → {parts[1]}")
            print("\n   But Android code expects 0-based indexing:")
            print("     Index 0 → Red")
            print("     Index 1 → Yellow") 
            print("     Index 2 → Green")
            print("\n   🔧 FIX NEEDED: Adjust label indexing in Android code")
        else:
            print("✅ Labels appear to be 0-based indexed")
            
    except Exception as e:
        print(f"❌ Error reading labels: {e}")

def main():
    print("🚦 TRAFFIC LIGHT MODEL ANALYSIS")
    print("="*50)
    print("This script will analyze your TensorFlow Lite model")
    print("to find the exact requirements and fix classification issues.\n")
    
    # Try TensorFlow analysis first
    if not analyze_with_tflite():
        # Fallback to basic analysis
        analyze_with_hexdump()
    
    # Always analyze labels
    analyze_labels()
    
    print("\n" + "="*60)
    print("📋 SUMMARY & RECOMMENDATIONS")
    print("="*60)
    print("Based on the analysis above:")
    print("1. Check if input size matches (look for SIZE MISMATCH)")
    print("2. Use correct normalization approach based on input type")
    print("3. Fix label indexing if 1-based indexing detected")
    print("4. Test with the recommended NORM_APPROACH value")
    print("\nRun this analysis and share the output to get specific fixes!")

if __name__ == "__main__":
    main()
