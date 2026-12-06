from app.conversation import handle_turn

def main():
    messages = []

    while True:
        user_input = input("You: ")

        if user_input.lower() in ["quit", "exit"]:
            break

        reply, messages = handle_turn(user_input, messages)
        print(f"Simba: {reply}")

if __name__ == "__main__":
    main()