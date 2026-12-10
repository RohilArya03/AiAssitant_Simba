from app.config import DEFAULT_THRESHOLD, MAX_THRESHOLD, MIN_THRESHOLD

def compute_threshold(readings: list, factor: float = 1.5, quantile: float = 0.3) -> float:
    """Pick a speech threshold relative to the quiet-room level in the readings."""
    if not readings:
        return DEFAULT_THRESHOLD
    ordered = sorted(readings)
    noise_floor = ordered[int(len(ordered) * quantile)]
    threshold = noise_floor * factor
    return max(MIN_THRESHOLD, min(MAX_THRESHOLD, threshold))

class EndpointDetector:
    """Decides when a spoken phrase has ended, from a stream of loudness readings."""

    def __init__(self, threshold: float, silence_seconds: float = 1.0,
                 max_seconds: float = 15.0, no_speech_timeout: float = 6.0):
        self.threshold = threshold
        self.silence_seconds = silence_seconds
        self.max_seconds = max_seconds
        self.no_speech_timeout = no_speech_timeout
        self.speech_started = False
        self.silence = 0.0
        self.elapsed = 0.0

    def update(self, rms: float, chunk_seconds: float) -> bool:
        """Feed one chunk's loudness; return True when recording should stop."""
        self.elapsed += chunk_seconds

        if not self.speech_started:
            if rms > self.threshold:
                self.speech_started = True
                self.silence = 0.0
        else:
            if rms >= self.threshold:
                self.silence = 0.0
            else:
                self.silence += chunk_seconds

        if self.silence >= self.silence_seconds:
            return True

        if self.elapsed >= self.max_seconds:
            return True

        if not self.speech_started and self.elapsed >= self.no_speech_timeout:
            return True

        return False
