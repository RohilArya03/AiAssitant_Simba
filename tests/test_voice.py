from unittest.mock import patch
from app.voice.recorder import record_audio
from unittest.mock import MagicMock, patch
from app.voice import transcriber


def test_record_audio_records_mono_16khz_and_saves_to_path():
    with patch("app.voice.recorder.sd") as fake_sd, \
         patch("app.voice.recorder.write") as fake_write:
        record_audio(2, "out.wav")

    args, kwargs = fake_sd.rec.call_args
    assert args[0] == 32000          # 2 seconds x 16000 samples
    assert kwargs["samplerate"] == 16000
    assert kwargs["channels"] == 1
    write_args = fake_write.call_args[0]
    assert write_args[0] == "out.wav"
    assert write_args[1] == 16000

def test_transcribe_joins_and_cleans_segment_text():
    fake_model = MagicMock()
    fake_model.transcribe.return_value = (
        iter([MagicMock(text=" Hello"), MagicMock(text=" world ")]),
        None,
    )

    with patch("app.voice.transcriber._get_model", return_value=fake_model):
        result = transcriber.transcribe("any.wav")

    assert result == "Hello world"