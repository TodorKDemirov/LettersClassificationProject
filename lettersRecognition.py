from torchvision.datasets import EMNIST
from tensorflow.keras.utils import to_categorical
from keras import layers
from keras import models
import tensorflow as tf
import os
import datetime

train_data = EMNIST(root="data", split="letters", train=True, download=True)
test_data = EMNIST(root="data", split="letters", train=False, download=True)

train_images = train_data.data.numpy().reshape((-1, 28, 28, 1)).astype("float32") / 255
test_images = test_data.data.numpy().reshape((-1, 28, 28, 1)).astype("float32") / 255

train_labels = to_categorical((train_data.targets - 1).numpy(), 26)
test_labels = to_categorical((test_data.targets - 1).numpy(), 26)

model = models.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dropout(0.1))
model.add(layers.Dense(26, activation='softmax'))

model.compile(
        # optimizer=tf.keras.optimizers.Adam(0.001),
        optimizer='rmsprop',
        loss='categorical_crossentropy',
        metrics=['accuracy'])

logdir = os.path.join("logs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
tboard_callback = tf.keras.callbacks.TensorBoard(log_dir=logdir,
                                                histogram_freq=1,
                                                profile_batch='1,5')

model.fit(train_images, train_labels, epochs=5, batch_size=64, callbacks=[tboard_callback])
test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f'Test Accuracy: {test_acc}')
print(f'Test Loss: {test_loss}')
print('Demo finished')