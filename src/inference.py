import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("edge_model.h5")

def predict(sample):
    sample = np.expand_dims(sample, axis=0)
    return model.predict(sample)

if __name__ == "__main__":
    dummy_input = np.random.rand(64,64,1)
    prediction = predict(dummy_input)
    print("Prediction:", prediction)
