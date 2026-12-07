from app.conversation import handle_turn
from app.voice.recorder import record_audio
from app.voice.speaker import speak
from app.voice.transcriber import transcribe

AUDIO_PATH = "recording.wav"


def main():
    messages = []
    while True:
        command = input("Press Enter to speak (or type quit): ")
        if command.lower() in ["quit", "exit"]:
            break

        record_audio(5, AUDIO_PATH)
        text = transcribe(AUDIO_PATH)

        if not text:
            print("I didn't catch that.")
            continue

        print(f"You said: {text}")
        reply, messages = handle_turn(text, messages)
        speak(reply)
        print(f"Simba: {reply}")


if __name__ == "__main__":
    main()