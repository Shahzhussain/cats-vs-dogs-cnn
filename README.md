# Cats vs Dogs Image Classification CNN

A Convolutional Neural Network (CNN) project for classifying images of cats and dogs using TensorFlow/Keras. This project includes training, evaluation, and prediction scripts to build and deploy a binary image classifier.

## Features

- **CNN Architecture**: Custom-built CNN with convolutional, pooling, and dense layers
- **Data Preprocessing**: Automatic image resizing and normalization
- **Training & Evaluation**: Complete training pipeline with validation and performance metrics
- **Prediction Interface**: Interactive script for single-image predictions with confidence scores
- **Visualization**: Training history plots and prediction visualizations
- **Model Persistence**: Save and load trained models for reuse

## Prerequisites

- Python 3.7+
- TensorFlow 2.x
- Keras
- NumPy
- Matplotlib
- Pillow (PIL)
- Pickle (built-in)

## Installation

1. Clone or download this repository
2. Install required packages:
   ```bash
   pip install tensorflow numpy matplotlib pillow
   ```

## Dataset Preparation

1. Create the following directory structure:

   ```
   imageClassification_cnn/
   ├── training_set/
   │   ├── cats/
   │   └── dogs/
   └── test_set/
       ├── cats/
       └── dogs/
   ```

2. Place your training images in `training_set/cats/` and `training_set/dogs/`
3. Place your test images in `test_set/cats/` and `test_set/dogs/`
4. Ensure images are in common formats (JPEG, PNG, etc.)

## Usage

### 1. Training the Model

Run the training script:

```bash
python import.py
```

This will:

- Load and preprocess the training/test datasets
- Build and train the CNN model for 10 epochs
- Save the trained model as `cats_vs_dogs_trained_model.h5`
- Save training history as `training_history.pkl`

### 2. Evaluating the Model

Run the evaluation script:

```bash
python eval.py
```

This will:

- Load the trained model
- Evaluate performance on test data
- Display training history plots
- Show sample predictions with visualizations
- Print model architecture summary

### 3. Making Predictions

Run the prediction script:

```bash
python predict.py
```

This will:

- Load the trained model
- Provide an interactive interface for image prediction
- Display prediction results with confidence scores
- Show visual confirmation of predictions

## Model Architecture

```
Input (256x256x3)
    ↓
Conv2D (32 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (64 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Conv2D (128 filters, 3x3) + ReLU
    ↓
MaxPooling2D (2x2)
    ↓
Flatten
    ↓
Dense (512 units) + ReLU
    ↓
Dense (1 unit) + Sigmoid
    ↓
Output (Binary classification)
```

## File Descriptions

- `import.py`: Training script - builds, trains, and saves the CNN model
- `eval.py`: Evaluation script - loads model, evaluates performance, visualizes results
- `predict.py`: Prediction script - interactive interface for single-image classification
- `cats_vs_dogs_trained_model.h5`: Saved trained model (generated after training)
- `training_history.pkl`: Training history data (generated after training)
- `kaggle.json`: Kaggle API credentials (if using Kaggle datasets)

## Results & Performance

After training for 10 epochs with the default architecture:

- Expected test accuracy: 80-90% (varies based on dataset quality and size)
- Model size: ~10-20 MB
- Training time: 5-15 minutes (depending on hardware and dataset size)

## Customization

### Modifying Model Architecture

Edit the model definition in `import.py`:

```python
model = keras.Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(256,256,3)),
    # Add more layers as needed
    # ...
])
```

### Changing Image Size

Update the `image_size` parameter in dataset loading:

```python
training_ds = keras.utils.image_dataset_from_directory(
    directory='training_set',
    image_size=(256, 256)  # Change this value
)
```

### Adjusting Training Parameters

Modify training settings in `import.py`:

```python
history = model.fit(training_ds, epochs=10, validation_data=test_ds)  # Change epochs
```

## Troubleshooting

1. **Memory Issues**: Reduce batch size in dataset loading
2. **Low Accuracy**: Increase epochs, add more layers, or use data augmentation
3. **Import Errors**: Ensure all required packages are installed
4. **File Not Found**: Check dataset directory structure and paths

## Contributing

Feel free to fork this repository and submit pull requests with improvements!

## License

This project is open-source and available under the MIT License.
