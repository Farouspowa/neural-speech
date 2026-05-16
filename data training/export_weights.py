import numpy as np
from tensorflow.keras.models import load_model

model = load_model("embedded_model.h5", compile=False)

layers = model.layers

dense1_w, dense1_b = layers[0].get_weights()
dense2_w, dense2_b = layers[1].get_weights()
dense3_w, dense3_b = layers[2].get_weights()

f = open("weights.h", "w")

f.write("#ifndef WEIGHTS_H\n")
f.write("#define WEIGHTS_H\n\n")

# ======================================================
# DENSE 1
# ======================================================

f.write("const float dense1_weights[] = {\n")

for v in dense1_w.flatten():
    f.write(f"{v:.8f}f,\n")

f.write("};\n\n")

f.write("const float dense1_bias[] = {\n")

for v in dense1_b:
    f.write(f"{v:.8f}f,\n")

f.write("};\n\n")

# ======================================================
# DENSE 2
# ======================================================

f.write("const float dense2_weights[] = {\n")

for v in dense2_w.flatten():
    f.write(f"{v:.8f}f,\n")

f.write("};\n\n")

f.write("const float dense2_bias[] = {\n")

for v in dense2_b:
    f.write(f"{v:.8f}f,\n")

f.write("};\n\n")

# ======================================================
# DENSE 3
# ======================================================

f.write("const float dense3_weights[] = {\n")

for v in dense3_w.flatten():
    f.write(f"{v:.8f}f,\n")

f.write("};\n\n")

f.write("const float dense3_bias[] = {\n")

for v in dense3_b:
    f.write(f"{v:.8f}f,\n")

f.write("};\n\n")

f.write("#endif\n")

f.close()

print("weights.h generated.")