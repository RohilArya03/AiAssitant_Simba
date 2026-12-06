import sounddevice as sd
from scipy.io.wavfile import write


def record_audio(seconds,path):
    fs = 16000  # Sample rate
    print(f"Recording for {seconds} seconds...")
    recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()  # Wait until recording is finished
    write(path, fs, recording)  # Save as WAV file
    print(f"Recording saved to {path}")