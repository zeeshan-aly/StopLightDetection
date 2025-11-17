#!/usr/bin/env python3
"""
Script to inspect TensorFlow Lite model details
Helps understand input/output tensor shapes and types
"""

try:
    import tensorflow as tf
    import numpy as np
    import os
    
    # Model path
    model_path = r'app\src\main\assets\stoplight.tflite'
    
    if not os.path.exists(model_path):
        print(f"Model file not found at: {model_path}")
        exit(1)
    
    print("Loading TensorFlow Lite model...")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    # Get input details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\n" + "="*50)
    print("INPUT TENSOR DETAILS")
    print("="*50)
    for i, detail in enumerate(input_details):
        print(f"Input {i}:")
        print(f"  Name: {detail['name']}")
        print(f"  Shape: {detail['shape']}")
        print(f"  Type: {detail['dtype']}")
        print(f"  Quantization: {detail.get('quantization_parameters', {})}")
        print()
    
    print("="*50)
    print("OUTPUT TENSOR DETAILS")
    print("="*50)
    for i, detail in enumerate(output_details):
        print(f"Output {i}:")
        print(f"  Name: {detail['name']}")
        print(f"  Shape: {detail['shape']}")
        print(f"  Type: {detail['dtype']}")
        print(f"  Quantization: {detail.get('quantization_parameters', {})}")
        print()
    
    # Try to determine model type
    if len(output_details) == 1:
        output_shape = output_details[0]['shape']
        if len(output_shape) == 2 and output_shape[1] <= 10:
            print("MODEL TYPE: Classification")
            print(f"Number of classes: {output_shape[1]}")
        else:
            print("MODEL TYPE: Unknown classification variant")
    elif len(output_details) >= 3:
        print("MODEL TYPE: Object Detection")
        for i, detail in enumerate(output_details):
            name = detail['name'].lower()
            if 'box' in name or 'location' in name:
                print(f"  Boxes tensor: {detail['shape']}")
            elif 'class' in name or 'category' in name:
                print(f"  Classes tensor: {detail['shape']}")
            elif 'score' in name or 'confidence' in name:
                print(f"  Scores tensor: {detail['shape']}")
    else:
        print("MODEL TYPE: Unknown")
    
    # Expected input size
    if input_details:
        input_shape = input_details[0]['shape']
        if len(input_shape) == 4:  # [batch, height, width, channels]
            print(f"\nEXPECTED INPUT SIZE: {input_shape[1]}x{input_shape[2]}x{input_shape[3]}")
            print(f"Current Android code uses: 320x320x3")
            if input_shape[1] != 320 or input_shape[2] != 320:
                print("⚠️  SIZE MISMATCH DETECTED!")
                print(f"   Model expects: {input_shape[1]}x{input_shape[2]}")
                print("   Android code uses: 320x320")

except ImportError:
    print("TensorFlow not installed. Please install with: pip install tensorflow")
    print("\nAlternatively, you can use this information to understand the issue:")
    print("1. The current Android code assumes 320x320 input")
    print("2. The model might expect different dimensions")
    print("3. Check if the model is for classification or object detection")
    
except Exception as e:
    print(f"Error inspecting model: {e}")
    print("\nCommon issues:")
    print("1. Model file is corrupted")
    print("2. Unsupported TensorFlow Lite version")
    print("3. Model was created with incompatible tools")
