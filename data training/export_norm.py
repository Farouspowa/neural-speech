import numpy as np

mean = np.load("mean.npy")
std  = np.load("std.npy")

f = open("norm.h", "w")

f.write("#ifndef NORM_H\n")
f.write("#define NORM_H\n\n")

f.write(f"const float DATASET_MEAN = {mean}f;\n")
f.write(f"const float DATASET_STD  = {std}f;\n\n")

f.write("#endif\n")

f.close()

print("norm.h generated.")