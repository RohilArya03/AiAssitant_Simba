from faster_whisper import WhisperModel

_model = None

def _get_model():
    """Load the Whisper model on first use and reuse it afterwards."""
    global _model
    if _model is None:
        _model = WhisperModel("base.en", device="cpu", compute_type="int8")
    return _model

def transcribe(path: str):
    """Transcribe an audio file using the Whisper model."""
    model = _get_model()
    segments, _ = model.transcribe(path,
                                   vad_filter=True,
                                   condition_on_previous_text=False)
    return " ".join(segment.text.strip() for segment in segments).strip()