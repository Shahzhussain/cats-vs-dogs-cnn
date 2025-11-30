import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import numpy as np
import pickle

print("🚀 Starting Model Evaluation...")

# Load the trained model
model = keras.models.load_model('cats_vs_dogs_trained_model.h5')
print("✅ Model loaded successfully!")

# Load test data and save class names FIRST
test_ds_original = keras.utils.image_dataset_from_directory(
    directory='test_set',
    labels="inferred",
    label_mode="int", 
    batch_size=32,
    image_size=(256, 256)
)

# Get class names before mapping
class_names = test_ds_original.class_names
print(f"✅ Test data loaded: Found {len(test_ds_original.file_paths)} files belonging to {len(class_names)} classes")
print(f"📝 Class names: {class_names}")

# Normalize function
def process(image, label):
    image = tf.cast(image/255., tf.float32)
    return image, label

# Create mapped dataset for evaluation
test_ds = test_ds_original.map(process)

# Load training history
try:
    with open('training_history.pkl', 'rb') as f:
        history = pickle.load(f)
    print("✅ Training history loaded!")
except:
    print("⚠️  No training history found")
    history = None

# 1. Evaluate on Test Data
print("\n" + "="*50)
print("📊 MODEL EVALUATION RESULTS")
print("="*50)

test_loss, test_accuracy = model.evaluate(test_ds)
print(f"🎯 Test Accuracy: {test_accuracy:.2%}")
print(f"📉 Test Loss: {test_loss:.4f}")

# 2. Plot Training History
if history is not None:
    print("\n" + "="*50)
    print("📈 TRAINING HISTORY")
    print("="*50)
    
    plt.figure(figsize=(15, 5))
    
    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], label='Training Accuracy', linewidth=2, marker='o')
    plt.plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2, marker='s')
    plt.title('Model Accuracy', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], label='Training Loss', linewidth=2, marker='o')
    plt.plot(history['val_loss'], label='Validation Loss', linewidth=2, marker='s')
    plt.title('Model Loss', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

    # Print final metrics
    final_train_acc = history['accuracy'][-1]
    final_val_acc = history['val_accuracy'][-1]
    final_train_loss = history['loss'][-1]
    final_val_loss = history['val_loss'][-1]
    
    print(f"\n📊 FINAL EPOCH RESULTS:")
    print(f"   Training Accuracy: {final_train_acc:.2%}")
    print(f"   Validation Accuracy: {final_val_acc:.2%}")
    print(f"   Training Loss: {final_train_loss:.4f}")
    print(f"   Validation Loss: {final_val_loss:.4f}")
    
    # Check for overfitting
    accuracy_gap = final_train_acc - final_val_acc
    if accuracy_gap > 0.15:
        print(f"⚠️  WARNING: Possible overfitting (accuracy gap: {accuracy_gap:.2%})")
    elif accuracy_gap > 0.10:
        print(f"📝 Note: Moderate overfitting (accuracy gap: {accuracy_gap:.2%})")
    else:
        print(f"✅ Good generalization (accuracy gap: {accuracy_gap:.2%})")

# 3. Make Sample Predictions
print("\n" + "="*50)
print("🔮 SAMPLE PREDICTIONS")
print("="*50)

# Get one batch for predictions
for images, true_labels in test_ds.take(1):
    # Make predictions
    predictions = model.predict(images, verbose=0)
    predicted_classes = (predictions > 0.5).astype(int).flatten()
    true_labels = true_labels.numpy()
    
    print("First 12 predictions:")
    print(f"True labels:    {true_labels[:12]}")
    print(f"Predictions:    {predicted_classes[:12]}")
    print(f"Confidence:     {predictions[:12].flatten().round(3)}")
    
    # Calculate accuracy for this batch
    batch_accuracy = np.mean(predicted_classes == true_labels)
    print(f"\nBatch accuracy: {batch_accuracy:.2%}")
    
    # Count correct vs wrong predictions in this batch
    correct_predictions = np.sum(predicted_classes == true_labels)
    total_predictions = len(true_labels)
    print(f"Correct: {correct_predictions}/{total_predictions}")

# 4. Visualize Predictions
print("\n" + "="*50)
print("🖼️  VISUALIZING PREDICTIONS")
print("="*50)

def plot_predictions(images, true_labels, predictions, class_names, confidence):
    plt.figure(figsize=(15, 10))
    for i in range(12):
        plt.subplot(3, 4, i+1)
        plt.imshow(images[i].numpy().astype('uint8'))
        
        # Color code: green for correct, red for wrong
        color = 'green' if predictions[i] == true_labels[i] else 'red'
        result = "✓ CORRECT" if predictions[i] == true_labels[i] else "✗ WRONG"
        
        plt.title(f'{result}\nTrue: {class_names[true_labels[i]]}\nPred: {class_names[predictions[i]]}\nConf: {confidence[i]:.3f}', 
                 color=color, fontsize=10, fontweight='bold')
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# Visualize the batch
for images, true_labels in test_ds.take(1):
    predictions = model.predict(images, verbose=0)
    predicted_classes = (predictions > 0.5).astype(int).flatten()
    confidence = predictions.flatten()
    
    plot_predictions(images, true_labels.numpy(), predicted_classes, class_names, confidence)  # FIXED: Use class_names

# 5. Model Summary
print("\n" + "="*50)
print("🏗️  MODEL ARCHITECTURE SUMMARY")
print("="*50)
model.summary()

print("\n" + "🎉 EVALUATION COMPLETE!")
print("💾 Your model is ready for predictions!")
print("📊 Test Accuracy: {:.2%}".format(test_accuracy))