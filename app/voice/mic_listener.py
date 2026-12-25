import queue

import sounddevice as sd

from app.voice.recorder import (
    drain_queue, record_from_queue, calibrate_from_queue,
    SAMPLE_RATE, BLOCK_SIZE,
)


class MicListener:
    def __init__(self):
        self.q = queue.Queue()

        def callback(indata, frames, time_info, status):
            # put a copy of indata in self.q (sounddevice reuses its buffer)
            self.q.put(indata.copy())

        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                                     blocksize=BLOCK_SIZE, callback=callback)
        self.stream.start()
        self.threshold = calibrate_from_queue(self.q)

    def listen(self):
        drain_queue(self.q)
        return record_from_queue(self.q, self.threshold)

    def drain(self):
        drain_queue(self.q)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        # stop and close the stream
        self.stream.stop()
        self.stream.close()