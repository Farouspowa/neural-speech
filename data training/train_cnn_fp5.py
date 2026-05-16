"""
train_cnn_fp5.py — Entraînement CNN Rouge/Bleu
ECE Paris — ING3 S6 Calcul Embarqué
"""

import numpy as np
import time

print("=" * 60)
print("FP5 — Entraînement CNN Rouge/Bleu")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. CHARGEMENT DES DONNÉES
# ─────────────────────────────────────────────

data = np.load("data_fp5.npz")

X_train = data['X_train']
y_train = data['y_train']

X_test = data['X_test']
y_test = data['y_test']

print(f"Train : {X_train.shape}")
print(f"Test  : {X_test.shape}")

# ─────────────────────────────────────────────
# 2. SHUFFLE
# ─────────────────────────────────────────────

np.random.seed(42)

indices = np.random.permutation(len(X_train))

X_train = X_train[indices]
y_train = y_train[indices]

# ─────────────────────────────────────────────
# 3. PAS DE NORMALISATION
#    Les MFCC GitHub sont déjà normalisés
# ─────────────────────────────────────────────

# Format CNN : (N, 48, 13, 1)

X_train = X_train[..., np.newaxis]
X_test  = X_test[..., np.newaxis]

# ─────────────────────────────────────────────
# 4. TENSORFLOW
# ─────────────────────────────────────────────

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

print(f"TensorFlow {tf.__version__}")

# ─────────────────────────────────────────────
# 5. CNN
# ─────────────────────────────────────────────

model = models.Sequential([

    layers.Input(shape=(48, 13, 1)),

    layers.Conv2D(
        8,
        (3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(
        16,
        (3, 3),
        activation='relu',
        padding='same'
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(32, activation='relu'),

    layers.Dropout(0.3),

    layers.Dense(2, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ─────────────────────────────────────────────
# 6. CALLBACKS
# ─────────────────────────────────────────────

early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-5,
    verbose=1
)

# ─────────────────────────────────────────────
# 7. ENTRAÎNEMENT
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("ENTRAÎNEMENT")
print("=" * 60)

t0 = time.time()

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

training_time = time.time() - t0

# ─────────────────────────────────────────────
# 8. ÉVALUATION TEST
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÉVALUATION TEST")
print("=" * 60)

y_pred = model.predict(X_test, verbose=0)

y_pred_labels = np.argmax(y_pred, axis=1)

accuracy = np.mean(y_pred_labels == y_test)

# Calcul MSE demandé dans ET7

y_test_onehot = tf.keras.utils.to_categorical(y_test, 2)

mse_test = np.mean((y_pred - y_test_onehot) ** 2)

for i in range(len(X_test)):

    real = "Rouge" if y_test[i] == 0 else "Bleu"
    pred = "Rouge" if y_pred_labels[i] == 0 else "Bleu"

    ok = "✓" if y_pred_labels[i] == y_test[i] else "✗"

    print(
        f"[{ok}] Réel: {real:5s} | "
        f"Prédit: {pred:5s} | "
        f"[{y_pred[i,0]:.3f}, {y_pred[i,1]:.3f}]"
    )

# ─────────────────────────────────────────────
# 9. RÉSUMÉ
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("RÉSUMÉ")
print("=" * 60)

print(f"Durée entraînement : {training_time:.1f} s")
print(f"Epochs             : {len(history.history['loss'])}")
print(f"MSE train final    : {history.history['loss'][-1]:.6f}")
print(f"MSE test           : {mse_test:.6f}")
print(f"Accuracy test      : {accuracy*100:.1f}%")

if mse_test < 0.05:
    print("ET7 VALIDÉ ✓")
else:
    print("ET7 NON VALIDÉ ✗")

# ─────────────────────────────────────────────
# 10. SAUVEGARDE
# ─────────────────────────────────────────────

model.save("model_fp5.keras")

print("\nModèle sauvegardé : model_fp5.keras")