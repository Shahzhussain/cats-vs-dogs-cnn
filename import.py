import tensorflow as tf
from tensorflow import keras
from keras import Sequential
from keras.layers import Dense,Conv2D,MaxPooling2D,Flatten,BatchNormalization,Dropout
import matplotlib.pyplot as plt

training_ds=keras.utils.image_dataset_from_directory(
    directory='training_set',
    labels="inferred",
    label_mode="int",
    batch_size=32,
    image_size=(256, 256)
)
test_ds=keras.utils.image_dataset_from_directory(
    directory='test_set',
    labels="inferred",
    label_mode="int",
    batch_size=32,
    image_size=(256, 256)
)
print(test_ds)
print(training_ds)

# Normalize the data
def process(image, label):
    image = tf.cast(image/255., tf.float32)
    return image, label

training_ds = training_ds.map(process)
test_ds = test_ds.map(process)

# Create CNN model
model = keras.Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(256,256,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(512, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history=model.fit(training_ds,epochs=10,validation_data=test_ds)
model.summary()
model.save('cats_vs_dogs_trained_model.h5')
print("Model saved!")
import pickle
with open('training_history.pkl', 'wb') as f:
    pickle.dump(history.history, f)
print("✅ Training history saved!")