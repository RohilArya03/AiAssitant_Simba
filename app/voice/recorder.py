import queue
import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

from app.voice.endpoint import EndpointDetector, compute_threshold
from app.voice.speaker import play_ready_cue

SAMPLE_RATE = 16000
BLOCK_SIZE = 1600            # 100 ms
BLOCK_SECONDS = 0.1
SKIP_BLOCKS = 3              # startup artifact
CALIBRATION_BLOCKS = 10      # first 1 s: measure the room


def record_audio(seconds,path):
    fs = 16000  # Sample rate
    print(f"Recording for {seconds} seconds...")
    recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()  # Wait until recording is finished
    write(path, fs, recording)  # Save as WAV file
    print(f"Recording saved to {path}")


def block_rms(block) -> float:
    """Compute the RMS loudness of a block of int16 audio samples (0 to 1)."""
    samples = block.astype("float32") / 32768
    return float(np.sqrt(np.mean(samples ** 2)))

def record_until_silence(path: str) -> None:
    """Record from the mic until the speaker stops talking, then save a WAV file."""
    audio_queue = queue.Queue()

    def callback(indata, frames, time_info, status):
        audio_queue.put(indata.copy())     # copy: sounddevice reuses the buffer

    blocks = []
    readings = []
    detector = None

    print("Getting Ready...")
    play_ready_cue()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        blocksize=BLOCK_SIZE, callback=callback):
        while True:
            block = audio_queue.get()
            blocks.append(block)
            rms = block_rms(block)

            if len(blocks) <= CALIBRATION_BLOCKS:
                if len(blocks) > SKIP_BLOCKS:
                    readings.append(rms)
                if len(blocks) == CALIBRATION_BLOCKS:
                    threshold = compute_threshold(readings)
                    detector = EndpointDetector(threshold)
                    print(f"Calibrated threshold: {threshold:.4f}")
                    print("Listening...")
                continue
            else:
                if detector.update(rms, BLOCK_SECONDS):
                    break
    audio_data = np.concatenate(blocks, axis=0)
    write(path, SAMPLE_RATE, audio_data)
    print(f"Recording saved to {path}")

def drain_queue(q: queue.Queue) -> None:
    """Drain all items from the given queue."""
    while not q.empty():
        try:
            q.get_nowait()
        except queue.Empty:
            break

def record_from_queue(q: queue.Queue, threshold: float) -> np.ndarray:
    audio_blocks = []
    detector = EndpointDetector(threshold)
    while True:
        block = q.get()
        audio_blocks.append(block)
        rms = block_rms(block)
        if detector.update(rms, BLOCK_SECONDS):
            break
    return np.concatenate(audio_blocks, axis=0)

def calibrate_from_queue(q: queue.Queue) -> float:
    readings = []
    for i in range(CALIBRATION_BLOCKS):
        block = q.get()
        # if this is past the startup blocks (i >= SKIP_BLOCKS),
        # add the block's loudness to readings
        if i >= SKIP_BLOCKS:
            readings.append(block_rms(block))
    return compute_threshold(readings)