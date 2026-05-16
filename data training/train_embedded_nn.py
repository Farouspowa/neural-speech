import os
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# =========================================================
# LOAD DATASET
# =========================================================

DATASET_DIR = "dataset"

X = []
y = []

label_map = {}
label_id = 0

for word in os.listdir(DATASET_DIR):

    word_path = os.path.join(DATASET_DIR, word)

    if not os.path.isdir(word_path):
        continue

    label_map[word] = label_id

    for file in os.listdir(word_path):

        if file.endswith(".npy"):

            mfcc = np.load(os.path.join(word_path, file))

            X.append(mfcc.flatten())
            y.append(label_id)

    label_id += 1

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("X shape :", X.shape)

# =========================================================
# NORMALIZATION
# =========================================================

mean = np.mean(X)
std  = np.std(X)

X = (X - mean) / std

np.save("mean.npy", mean)
np.save("std.npy", std)

# =========================================================
# LABELS
# =========================================================

y_cat = to_categorical(y)

# =========================================================
# SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.2,
    random_state=42
)

# =========================================================
# MODEL
# =========================================================

model = Sequential()

model.add(Dense(32, activation='relu', input_shape=(X.shape[1],)))
model.add(Dense(16, activation='relu'))
model.add(Dense(len(label_map), activation='softmax'))

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['accuracy']
)

model.summary()

# =========================================================
# TRAIN
# =========================================================

model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=8,
    validation_data=(X_test, y_test)
)

# =========================================================
# EVALUATE
# =========================================================

loss, acc = model.evaluate(X_test, y_test)

print("\n================")
print("MSE :", loss)
print("ACC :", acc * 100)

# =========================================================
# SAVE
# =========================================================

model.save("embedded_model.h5")

print("\nModel saved.")
print(label_map)