from app.orchestration.router import answer_question


def handle_turn(user_input: str, messages: list) -> tuple:
    """Run one conversation turn; return (reply, updated history)."""
    assistant_reply = answer_question(user_input, history=messages)
    messages = messages + [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": assistant_reply},
    ]
    return assistant_reply, limit_conversation_history(messages)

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