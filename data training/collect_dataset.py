import serial
import numpy as np
import os
import time

PORT = "COM9"
BAUD = 115200

WORD = "ronflex"
SAVE_DIR = f"dataset/{WORD}"

os.makedirs(SAVE_DIR, exist_ok=True)

ser = serial.Serial(PORT, BAUD, timeout=1)

count = len(os.listdir(SAVE_DIR))

print("READY")
print("Appuie sur le bouton puis parle")

while True:

    line = ser.readline().decode(errors='ignore').strip()

    # Debug affichage Arduino
    if line:
        print(line)

    # Buffer plein → demander dump MFCC
    if "Buffer plein" in line:

        time.sleep(0.5)

        ser.write(b'M')

        print(">> Commande M envoyée")

    # Réception MFCC
    if "MFCC_START" in line:

        mfcc = []

        while True:

            line = ser.readline().decode(errors='ignore').strip()

            if "MFCC_END" in line:
                break

            try:
                vals = [float(x) for x in line.split(",")]
                mfcc.append(vals)
            except:
                pass

        mfcc = np.array(mfcc, dtype=np.float32)

        filename = f"{SAVE_DIR}/{WORD}_{count:03d}.npy"

        np.save(filename, mfcc)

        print("Saved:", filename)

        count += 1