import time

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
BLOCK_SIZE = 1600  # 100 ms of audio per block


def callback(indata, frames, time_info, status):
    samples = indata[:, 0].astype("float32") / 32768  # int16 -> -1..1
    rms = float(np.sqrt(np.mean(samples ** 2)))
    print(round(rms, 4))


print("Stay quiet for ~3 s, then talk normally, then stop. Recording 10 s...")
with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                    blocksize=BLOCK_SIZE, callback=callback):
    time.sleep(10)