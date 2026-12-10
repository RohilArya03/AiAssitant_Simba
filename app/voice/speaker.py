import subprocess

from app.config import VOICE, VOICE_RATE

READY_CUE_PATH = "/System/Library/Sounds/Pop.aiff"


def speak(text: str) -> None:
    """Speak the given text using the system's text-to-speech engine."""
    if not text.strip():
        return
    subprocess.run(["say", "-v", VOICE, "-r", str(VOICE_RATE)], input=text, text=True, check=True)

def play_ready_cue() -> None:
    try:
        subprocess.run(["afplay", READY_CUE_PATH], check=True)
    except (OSError, subprocess.CalledProcessError):
        pass