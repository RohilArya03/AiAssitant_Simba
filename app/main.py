from app.orchestration.router import answer_question

def limit_conversation_history(messages, max_turns=10):
    """
    Limit the conversation history to the last `max_length` messages. 
    Always has to be an even number of messages, since we need to have a user message and an assistant
    message to have a coherent conversation. If we have an odd number of messages, we will drop the oldest user message.
    """
    max_length = max_turns * 2  # Each turn consists of a user message and an assistant message
    if len(messages) > max_length:
        return messages[-max_length:]
    return messages


def main():
    messages = []

    while True:
        user_input = input("You: ")
        
        #Exit condition for now... should be inactivity for x amount of time later
        if user_input.lower() in ["quit", "exit"]:
            break

        # Get the Simbas reply from the LLM
        assistant_reply = answer_question(user_input, history=messages)


        print(f"Simba: {assistant_reply}")

        # Appending users input to conversation history
        messages.append({"role": "user", "content": user_input})
        # Appending the assistant's reply to conversation history
        messages.append({"role": "assistant", "content": assistant_reply})
        # Limit the conversation history to the last 10 messages
        messages = limit_conversation_history(messages)

if __name__ == "__main__":
    main()