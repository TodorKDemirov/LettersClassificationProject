import pandas as pd
import numpy as np
from tensorflow.keras.utils import to_categorical
import tensorflow as tf
import os

train_df = pd.read_csv("cmnist/train.csv")
test_df = pd.read_csv("cmnist/test.csv")

img_dir = "cmnist/allrgb"
label_col = "Russian"
num_classes = train_df[label_col].nunique()

train_images = tf.stack([
    tf.image.resize(
        tf.image.decode_png(
            tf.io.read_file(os.path.join(img_dir, f)),
            channels=3
        ),
        (28, 28)
    )
    for f in train_df["filename"]
])

test_images = tf.stack([
    tf.image.resize(
        tf.image.decode_png(
            tf.io.read_file(os.path.join(img_dir, f)),
            channels=3
        ),
        (28, 28)
    )
    for f in test_df["filename"]
])

train_images = tf.cast(train_images, tf.float32) / 255.0
test_images = tf.cast(test_images, tf.float32) / 255.0

train_labels = to_categorical(train_df[label_col], num_classes)
test_labels = to_categorical(test_df[label_col], num_classes)


np.save("ctrain_images.npy", train_images.numpy())
np.save("ctest_images.npy", test_images.numpy())

np.save("ctrain_labels.npy", train_labels)
np.save("ctest_labels.npy", test_labels)