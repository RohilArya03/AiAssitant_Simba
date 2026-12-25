from scipy.io.wavfile import write
import time

from app.conversation import handle_turn
from app.voice.mic_listener import MicListener
from app.voice.speaker import speak
from app.voice.transcriber import transcribe

from app.voice.recorder import SAMPLE_RATE

AUDIO_PATH = "recording.wav"

def timed(label, fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    print(f"[{label}: {time.perf_counter() - start:.2f}s]")
    return result

def main():
    messages = []
    with MicListener() as mic:
        while True:
            command = input("Press Enter to speak (or type quit): ")
            if command.lower() in ["quit", "exit"]:
                break

            print("Listening for speech...")
            audio = mic.listen()
            write(AUDIO_PATH, SAMPLE_RATE, audio)
            text = timed("transcribe", transcribe, AUDIO_PATH)

            if not text:
                print("I didn't catch that.")
                speak("I didn't catch that.")
                mic.drain()
                continue

            print(f"You said: {text}")
            reply, messages = timed("agent", handle_turn, text, messages)
            print(f"Simba: {reply}")
            speak(reply)
            mic.drain()


if __name__ == "__main__":
    main()