import numpy as np
import keras
from keras import layers
from keras.layers import Input, Add, Dense, Activation, ZeroPadding2D, BatchNormalization, Flatten, Conv2D, AveragePooling2D, MaxPooling2D, GlobalMaxPooling2D
from keras.models import Model, load_model
from keras.preprocessing import image
#from keras.utils import layer_utils
#from keras.utils.data_utils import get_file
from keras.applications.imagenet_utils import preprocess_input
import pydot
from IPython.display import SVG
#from keras.utils.vis_utils import model_to_dot
from keras.utils import plot_model
from google.colab import files
#resnet_utils = files.upload()
from resnets_utils import *
from keras.initializers import glorot_uniform
import scipy.misc
import matplotlib.pyplot as plt
from matplotlib.pyplot import imshow
%matplotlib inline

import keras.backend as K
K.set_image_data_format('channels_last')


#Residual block
def identity_block(X, filters):
  F1, F2, F3 = filters
  X_shortcut = X

  X = layers.Conv2D(F1, (1, 1))(X)
  X = layers.BatchNormalization()(X)
  X = layers.Activation("relu")(X)

  X = layers.Conv2D(F2, (3, 3), padding="same")(X)
  X = layers.BatchNormalization()(X)
  X = layers.Activation("relu")(X)

  X = layers.Conv2D(F3, (1, 1))(X)
  X = layers.BatchNormalization()(X)

  X = layers.Add()([X, X_shortcut])
  X = layers.Activation("relu")(X)

  return X

def convolution_block(X, filters, stride=2):
  F1, F2, F3 = filters
  X_shortcut = X

  X = layers.Conv2D(F1, (1, 1), strides=stride)(X)
  X = layers.BatchNormalization()(X)
  X = layers.Activation("relu")(X)

  X = layers.Conv2D(F2, (3, 3), padding="same")(X)
  X = layers.BatchNormalization()(X)
  X = layers.Activation("relu")(X)

  X = layers.Conv2D(F3, (1, 1))(X)
  X = layers.BatchNormalization()(X)

  X_shortcut = layers.Conv2D(F3, (1, 1), strides=stride)(X_shortcut)
  X_shortcut = layers.BatchNormalization()(X_shortcut)

  X = layers.Add()([X, X_shortcut])
  X = layers.Activation("relu")(X)

  return X

#Dummy data
num_samples = 1000
X = np.random.randn(num_samples, 64, 64, 3).astype("float32") / 255
y = np.random.randn(num_samples, 2)

split = int(0.8 * num_samples)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
X_train.shape, y_train.shape, X_test.shape, y_test.shape

#Bulid model
def build_model(input_shape=(64, 64, 3), classes=2):
  inputs = keras.Input(shape=input_shape)
  X = layers.ZeroPadding2D((3, 3))(inputs)

  X = layers.Conv2D(64, (7, 7), strides=2)(X)
  X = layers.BatchNormalization()(X)
  X = layers.Activation("relu")(X)
  X = layers.MaxPooling2D((3, 3), strides=2)(X)

  X = convolution_block(X, [64,64,256])
  X = identity_block(X, [64,64,256])

  X = convolution_block(X, [128,128,512])
  X = identity_block(X, [128,128,512])

  X = layers.GlobalAveragePooling2D()(X)
  outputs = layers.Dense(classes, activation="softmax")(X)

  model = keras.Model(inputs=inputs, outputs=outputs)
  return model

model = build_model()
model.summary()

#Compile
model.compile(optimizer=keras.optimizers.Adam(),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

history = model.fit(X_train, y_train,
                    epochs=20, validation_data=(X_test, y_test),
                    batch_size=32)
model.evaluate(X_test, y_test)

plt.figure()
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title("Loss Curve")
plt.show()

plt.figure()
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title("Accuracy Curve")
plt.show()

model.save("resnets_model.keras")
