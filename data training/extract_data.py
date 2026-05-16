"""
extract_data.py — Conversion training.txt / test.txt → data_fp5.npz
ECE Paris — ING3 S6 Neural Speech

Utilisation :
  1. Placer training.txt et test.txt dans le même dossier que ce script
  2. python extract_data.py
  3. Lance ensuite train_cnn_fp5.py
"""

import numpy as np
import re

def parse_c_float_array(filepath, n_samples, n_frames=48, n_mfcc=13):
    """
    Parse un fichier contenant un tableau C de type :
      const float name[N][48][13] = { ... };
    Retourne un numpy array de shape (n_samples, n_frames, n_mfcc).
    """
    with open(filepath, 'r') as f:
        text = f.read()

    # Extraire tous les flottants
    numbers = re.findall(r'[-+]?\d*\.\d+|\d+', text)
    values = np.array([float(x) for x in numbers], dtype=np.float32)

    expected = n_samples * n_frames * n_mfcc

    print(f"  Valeurs extraites : {len(values)} / attendu : {expected}")

    # Padding si légèrement trop court
    if len(values) < expected:
        values = np.pad(values, (0, expected - len(values)))

    values = values[:expected]
    return values.reshape(n_samples, n_frames, n_mfcc)


if __name__ == "__main__":
    import os

    TRAINING_FILE = "training.txt"
    TEST_FILE     = "test.txt"
    OUTPUT_FILE   = "data_fp5.npz"

    # ── Entraînement ──────────────────────────────────────────
    print(f"Lecture de {TRAINING_FILE}...")
    X_train_raw = parse_c_float_array(TRAINING_FILE, n_samples=100)
    # 50 premières = Rouge (label 0), 50 suivantes = Bleu (label 1)
    y_train = np.array([0]*50 + [1]*50, dtype=np.int32)
    print(f"  Shape : {X_train_raw.shape}")

    # ── Test ──────────────────────────────────────────────────
    print(f"Lecture de {TEST_FILE}...")
    X_test_raw = parse_c_float_array(TEST_FILE, n_samples=10)
    # 5 premières = Rouge (label 0), 5 suivantes = Bleu (label 1)
    y_test = np.array([0]*5 + [1]*5, dtype=np.int32)
    print(f"  Shape : {X_test_raw.shape}")

    # ── Sauvegarde ────────────────────────────────────────────
    np.savez(OUTPUT_FILE,
             X_train=X_train_raw, y_train=y_train,
             X_test=X_test_raw,   y_test=y_test)

    print(f"\nSauvegardé dans {OUTPUT_FILE}")
    print(f"Train : {X_train_raw.shape}  —  {np.bincount(y_train)}")
    print(f"Test  : {X_test_raw.shape}   —  {np.bincount(y_test)}")
    print("\nPrêt pour train_cnn_fp5.py !")