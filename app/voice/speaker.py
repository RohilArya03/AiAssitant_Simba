import subprocess

def speak(text: str) -> None:
    """Speak the given text using the system's text-to-speech engine."""
    if not text.strip():
        return
    subprocess.run(["say"], input=text, text=True, check=True)