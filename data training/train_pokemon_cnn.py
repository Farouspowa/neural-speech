import os
import numpy as np

from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.utils import to_categorical

# =========================================================
# CHARGEMENT DATASET
# =========================================================

DATASET_PATH = "dataset"

WORDS = {
    "pikachu": 0,
    "salameche": 1,
    "ronflex": 2
}

X = []
y = []

for word, label in WORDS.items():

    folder = os.path.join(DATASET_PATH, word)

    for file in os.listdir(folder):

        if file.endswith(".npy"):

            path = os.path.join(folder, file)

            mfcc = np.load(path)

            X.append(mfcc)
            y.append(label)

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("Dataset shape :", X.shape)
print("Labels shape  :", y.shape)

# =========================================================
# NORMALISATION
# =========================================================

mean = np.mean(X)
std  = np.std(X)

X = (X - mean) / std

print("Mean =", mean)
print("Std  =", std)

# =========================================================
# FORMAT CNN
# =========================================================

X = X[..., np.newaxis]

y = to_categorical(y, num_classes=3)

# =========================================================
# SPLIT TRAIN / TEST
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train :", X_train.shape)
print("Test  :", X_test.shape)

# =========================================================
# CNN
# =========================================================

model = Sequential([

    Input(shape=(61, 13, 1)),

    Conv2D(
        32,
        (3,3),
        activation='relu',
        padding='same'
    ),

    MaxPooling2D((2,2)),

    Conv2D(
        64,
        (3,3),
        activation='relu',
        padding='same'
    ),

    MaxPooling2D((2,2)),

    Flatten(),

    Dense(
        128,
        activation='relu'
    ),

    Dropout(0.2),

    Dense(
        3,
        activation='softmax'
    )
])

# =========================================================
# COMPILATION
# =========================================================

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['accuracy']
)

model.summary()

# =========================================================
# ENTRAINEMENT
# =========================================================

history = model.fit(
    X_train,
    y_train,
    epochs=150,
    batch_size=8,
    validation_data=(X_test, y_test)
)

# =========================================================
# EVALUATION
# =========================================================

loss, accuracy = model.evaluate(X_test, y_test)

print("\n======================")
print("RESULTATS")
print("======================")

print("MSE :", loss)
print("Accuracy :", accuracy * 100, "%")

# =========================================================
# SAUVEGARDE MODELE
# =========================================================

model.save("pokemon_cnn.keras")

np.save("mean.npy", mean)
np.save("std.npy", std)

print("\nModele sauvegarde.")