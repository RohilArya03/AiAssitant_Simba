import queue
import subprocess
from unittest.mock import patch

import pytest
import numpy as np
from app.config import MAX_THRESHOLD, MIN_THRESHOLD, VOICE, VOICE_RATE
from app.voice.endpoint import EndpointDetector, compute_threshold
from app.voice.recorder import block_rms, record_audio
from unittest.mock import MagicMock, patch
from app.voice import transcriber
from app.voice.speaker import READY_CUE_PATH, play_ready_cue, speak
from app.voice.recorder import drain_queue,record_from_queue,calibrate_from_queue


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

def test_speak_sends_text_to_say_on_stdin():
    with patch("app.voice.speaker.subprocess.run") as fake_run:
        speak("Rent is due on the 1st.")

    fake_run.assert_called_once_with(
        ["say", "-v", VOICE, "-r", str(VOICE_RATE)],
        input="Rent is due on the 1st.", text=True, check=True
    )

def test_speak_does_nothing_for_empty_text():
    with patch("app.voice.speaker.subprocess.run") as fake_run:
        speak("   ")

    fake_run.assert_not_called()

def test_detector_stops_after_speech_then_silence():
    detector = EndpointDetector(threshold=0.02, silence_seconds=1.0)

    assert detector.update(0.1, 0.5) is False   # speech
    assert detector.update(0.0, 0.5) is False   # 0.5 s of silence
    assert detector.update(0.0, 0.5) is True    # 1.0 s of silence: stop

def test_detector_ignores_short_pause_mid_sentence():
    detector = EndpointDetector(threshold=0.02, silence_seconds=1.0)

    assert detector.update(0.1, 0.5) is False
    assert detector.update(0.0, 0.5) is False   # short pause
    assert detector.update(0.1, 0.5) is False   # speech resumes, silence resets
    assert detector.update(0.0, 0.5) is False   # only 0.5 s of silence again
    assert detector.update(0.0, 0.5) is True    # now 1.0 s


def test_detector_stops_at_max_seconds_even_if_still_speaking():
    detector = EndpointDetector(threshold=0.02, max_seconds=2.0)

    assert detector.update(0.1, 1.0) is False
    assert detector.update(0.1, 1.0) is True


def test_detector_gives_up_if_no_speech_starts():
    detector = EndpointDetector(threshold=0.02, no_speech_timeout=3.0)

    for _ in range(5):
        assert detector.update(0.0, 0.5) is False   # 2.5 s, no speech yet
    assert detector.update(0.0, 0.5) is True        # 3.0 s: give up

def test_threshold_is_a_multiple_of_the_quiet_level():
    readings = [0.003, 0.003, 0.003, 0.003, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]

    assert compute_threshold(readings, factor=1.5) == pytest.approx(0.0045)

def test_block_rms_of_constant_signal():
    block = np.full((1600, 1), 16384, dtype="int16")   # half of full scale

    assert block_rms(block) == pytest.approx(0.5)

def test_compute_threshold_never_below_minimum():
    assert compute_threshold([0.0001] * 10) == MIN_THRESHOLD

def test_compute_threshold_never_above_maximum():
    assert compute_threshold([0.05] * 10) == MAX_THRESHOLD

def test_compute_threshold_unchanged_inside_range():
    assert compute_threshold([0.004] * 10) == pytest.approx(0.004 * 1.5)

def test_play_ready_cue_plays_the_cue_sound():
    with patch("app.voice.speaker.subprocess.run") as mock_run:
        play_ready_cue()
    mock_run.assert_called_once_with(["afplay", READY_CUE_PATH], check=True)

def test_play_ready_cue_does_not_raise_when_playback_fails():
    with patch("app.voice.speaker.subprocess.run",
               side_effect=subprocess.CalledProcessError(1, "afplay")):
        play_ready_cue()

def test_drain_queue_empties_queue():
    # This test ensures that after playing the ready cue, the audio queue is drained.
    # We'll simulate the audio queue and check that it's empty after calling play_ready_cue.
    q = queue.Queue()
    q.put("1")
    q.put("2")  # Simulate two items in the queue

    drain_queue(q)

    # After playing the cue, we expect the queue to be drained
    assert q.empty()

def test_drain_queue_on_empty_queue_does_not_raise():
    # This test ensures that if the audio queue is already empty, it remains empty after calling play_ready_cue.
    q = queue.Queue()  # Create an empty queue
    
    drain_queue(q)

    # After playing the cue, we expect the queue to still be empty
    assert q.empty()

def test_record_from_queue_stops_after_speech_ends():
    q = queue.Queue()
    speech = np.full((1600, 1), 3000, dtype=np.int16)
    silence = np.zeros((1600, 1), dtype=np.int16)
    q.put(speech)
    q.put(speech)
    q.put(speech)
    q.put(speech)
    q.put(speech)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    q.put(silence)
    # put 5 speech blocks in the queue
    # put 15 silence blocks in the queue

    audio = record_from_queue(q, 0.006)

    # assert audio is not empty (hint: len(audio) > 0)
    # assert some silence blocks were left unread (hint: q.qsize())
    assert len(audio) > 0
    assert q.qsize() > 0

def test_calibrate_from_queue_skips_startup_blocks():
    q = queue.Queue()
    dead = np.zeros((1600, 1), dtype=np.int16)
    quiet = np.full((1600, 1), 108, dtype=np.int16)
    q.put(dead)
    q.put(dead)
    q.put(dead)
    for _ in range(12):
        q.put(quiet)
    # put 3 dead blocks in the queue
    # put 12 quiet blocks in the queue (15 blocks in total)

    threshold = calibrate_from_queue(q)

    # assert threshold is about 0.005 (hint: pytest.approx(0.005, abs=0.0005))
    # assert 5 blocks are left unread (hint: q.qsize())
    assert threshold == pytest.approx(0.005, abs=0.0005)
    assert q.qsize() == 5