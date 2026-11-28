import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt


(xtrain, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
xtrain, x_test = xtrain / 255.0, x_test / 255.0

model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy'])

model.fit(xtrain, y_train, epochs=5)

testloss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc}")

predictions = model.predict(x_test)

plt.imshow(x_test[0], cmap=plt.cm.binary)
plt.title(f"Predicted: {predictions[0].argmax()}")
plt.show()