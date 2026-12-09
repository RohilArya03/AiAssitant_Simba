import time

from app.conversation import handle_turn
from app.voice.recorder import record_until_silence
from app.voice.speaker import speak
from app.voice.transcriber import transcribe

AUDIO_PATH = "recording.wav"

def timed(label, fn, *args, **kwargs):
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    print(f"[{label}: {time.perf_counter() - start:.2f}s]")
    return result

def main():
    messages = []
    while True:
        command = input("Press Enter to speak (or type quit): ")
        if command.lower() in ["quit", "exit"]:
            break

        record_until_silence(AUDIO_PATH)
        text = timed("transcribe", transcribe, AUDIO_PATH)

        if not text:
            print("I didn't catch that.")
            continue

        print(f"You said: {text}")
        reply, messages = timed("agent", handle_turn, text, messages)
        print(f"Simba: {reply}")
        speak(reply)


if __name__ == "__main__":
    main()