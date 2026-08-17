import tensorflow as tf
import tf2onnx

# Load your trained Keras model
model = tf.keras.models.load_model("saved_model/my_model")

# Convert to ONNX
spec = (tf.TensorSpec((None, 64, None, 1), tf.float32, name="input"),)
onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=13)

# Save ONNX model
with open("edge_model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

print("Model exported to edge_model.onnx")