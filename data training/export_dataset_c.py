import os
import numpy as np

DATASET_PATH = "dataset"

samples = []
labels = []

# =========================
# LOAD DATASET
# =========================

for word in os.listdir(DATASET_PATH):

    word_path = os.path.join(DATASET_PATH, word)

    if not os.path.isdir(word_path):
        continue

    for file in os.listdir(word_path):

        if file.endswith(".npy"):

            mfcc = np.load(os.path.join(word_path, file))

            samples.append(mfcc)
            labels.append(word)

samples = np.array(samples, dtype=np.float32)

print("Dataset shape :", samples.shape)

N_SAMPLES = samples.shape[0]
N_FRAMES  = samples.shape[1]
N_MFCC    = samples.shape[2]

# =========================
# EXPORT HEADER
# =========================

with open("dataset.h", "w") as f:

    f.write("#ifndef DATASET_H\n")
    f.write("#define DATASET_H\n\n")

    f.write(f"#define N_SAMPLES {N_SAMPLES}\n")
    f.write(f"#define N_FRAMES {N_FRAMES}\n")
    f.write(f"#define N_MFCC {N_MFCC}\n\n")

    f.write(
        f"float samples[N_SAMPLES][N_FRAMES][N_MFCC] = {{\n"
    )

    for sample in samples:

        f.write("{\n")

        for frame in sample:

            f.write("{")
            f.write(",".join(map(str, frame)))
            f.write("},\n")

        f.write("},\n")

    f.write("};\n\n")

    # labels
    f.write(
        f'int labels[N_SAMPLES] = {{\n'
    )

    label_map = {}

    idx = 0

    for l in sorted(set(labels)):
        label_map[l] = idx
        idx += 1

    for l in labels:
        f.write(f"{label_map[l]}, ")

    f.write("};\n\n")

    f.write("#endif\n")

print("dataset.h generated.")
print("Label map :", label_map)