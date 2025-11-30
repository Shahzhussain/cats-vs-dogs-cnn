import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image

print("🖼️ Image Prediction Script")
print("="*50)

# Load the trained model
model = keras.models.load_model('cats_vs_dogs_trained_model.h5')
print("✅ Model loaded successfully!")

# Class names (same as training)
class_names = ['cats', 'dogs']  # Update if your classes are different
print(f"📝 Class names: {class_names}")

def predict_image(image_path):
    """
    Predict whether an image is a cat or dog
    """
    try:
        # Load and preprocess the image
        img = Image.open(image_path)
        img = img.resize((256, 256))  # Resize to match training size
        img_array = np.array(img)
        
        # If image has transparency (RGBA), convert to RGB
        if img_array.shape[-1] == 4:
            img_array = img_array[:, :, :3]
        
        # Normalize the image
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        
        # Make prediction
        prediction = model.predict(img_array, verbose=0)
        confidence = prediction[0][0]
        
        # Determine class
        if confidence > 0.5:
            predicted_class = class_names[1]  # Dog
            confidence_percent = confidence * 100
        else:
            predicted_class = class_names[0]  # Cat
            confidence_percent = (1 - confidence) * 100
        
        return predicted_class, confidence_percent, img
    
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return None, None, None

def show_prediction(image_path, predicted_class, confidence, original_img):
    """
    Display the image with prediction results
    """
    plt.figure(figsize=(8, 6))
    plt.imshow(original_img)
    plt.title(f'Prediction: {predicted_class}\nConfidence: {confidence:.2f}%', 
              fontsize=14, fontweight='bold', pad=20)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# Main prediction loop
while True:
    print("\n" + "="*50)
    print("📁 How to provide image:")
    print("1. Enter full path (e.g., C:/Users/Name/Pictures/cat.jpg)")
    print("2. Enter relative path (e.g., test_image.jpg)")
    print("3. Type 'quit' to exit")
    print("="*50)
    
    image_path = input("\n🎯 Enter image path: ").strip()
    
    if image_path.lower() == 'quit':
        print("👋 Goodbye!")
        break
    
    # Check if file exists
    if not os.path.exists(image_path):
        print("❌ File not found! Please check the path.")
        continue
    
    print(f"📖 Processing: {os.path.basename(image_path)}")
    
    # Make prediction
    predicted_class, confidence, original_img = predict_image(image_path)
    
    if predicted_class:
        print(f"\n🎯 PREDICTION RESULT:")
        print(f"   Image: {os.path.basename(image_path)}")
        print(f"   Prediction: {predicted_class.upper()}")
        print(f"   Confidence: {confidence:.2f}%")
        
        # Show the image with prediction
        show_prediction(image_path, predicted_class, confidence, original_img)
    
    # Ask to continue
    continue_pred = input("\n🔍 Predict another image? (y/n): ").strip().lower()
    if continue_pred != 'y':
        print("👋 Goodbye!")
        break