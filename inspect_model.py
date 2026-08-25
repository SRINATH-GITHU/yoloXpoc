import onnxruntime as ort
import numpy as np

MODEL_PATH = "yolox_s.onnx"

session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])

print("=== Inputs ===")
for inp in session.get_inputs():
    print(f"name={inp.name}, shape={inp.shape}, type={inp.type}")

print("\n=== Outputs (declared) ===")
for out in session.get_outputs():
    print(f"name={out.name}, shape={out.shape}, type={out.type}")

# Run a dummy inference to see the REAL output shape
input_name = session.get_inputs()[0].name
input_shape = session.get_inputs()[0].shape
# Replace dynamic dims (strings / None) with 640
concrete_shape = [640 if isinstance(d, str) or d is None else d for d in input_shape]
if len(concrete_shape) == 4 and concrete_shape[0] in (None, 'batch', 0):
    concrete_shape[0] = 1

dummy = np.random.rand(*concrete_shape).astype(np.float32)
outputs = session.run(None, {input_name: dummy})

print("\n=== Actual output shapes from a real run ===")
for i, o in enumerate(outputs):
    print(f"output[{i}] shape={o.shape}")