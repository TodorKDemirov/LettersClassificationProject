import pandas as pd
import numpy as np
from keras import layers, models
import tensorflow as tf
import os
import datetime

train_df = pd.read_csv("cmnist/train.csv")
test_df = pd.read_csv("cmnist/test.csv")

img_dir = "cmnist/allrgb"
label_col = "Russian"
num_classes = train_df[label_col].nunique()

train_images = np.load("ctrain_images.npy")
test_images = np.load("ctest_images.npy")

train_labels = np.load("ctrain_labels.npy")
test_labels = np.load("ctest_labels.npy")

model = models.Sequential()
model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,3)))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(64, (3,3), activation='relu'))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dropout(0.3))
model.add(layers.Dense(num_classes, activation='softmax'))

model.compile(
    optimizer='rmsprop',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

logdir = os.path.join(
    "logs",
    datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
)

tboard_callback = tf.keras.callbacks.TensorBoard(
    log_dir=logdir,
    histogram_freq=1,
    profile_batch='1,5'
)
model.summary()


model.fit(
    train_images,
    train_labels,
    epochs=5,
    batch_size=64,
    callbacks=[tboard_callback]
)

test_loss, test_acc = model.evaluate(
    test_images,
    test_labels
)

print(f"Test Accuracy: {test_acc}")
print(f"Test Loss: {test_loss}")

#model.save("cyrillic_model.keras")