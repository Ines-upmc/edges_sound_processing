import tensorflow as tf
from model import build_model

# Dummy dataset for demo
X_train = tf.random.normal([100, 64, 64, 1])
y_train = tf.keras.utils.to_categorical(tf.random.uniform([100], maxval=2, dtype=tf.int32), num_classes=2)

model = build_model()
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=5, batch_size=16)
model.save("edge_model.h5")
