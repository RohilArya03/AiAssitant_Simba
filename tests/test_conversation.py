from unittest.mock import patch
from app.conversation import handle_turn


def test_handle_turn_returns_reply_and_updated_history():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    with patch("app.conversation.answer_question", return_value="Rent is due on the 1st.") as fake:
        reply, new_history = handle_turn("when is rent due?", history)

    assert reply == "Rent is due on the 1st."
    fake.assert_called_once_with("when is rent due?", history=history)
    assert new_history[-2:] == [
        {"role": "user", "content": "when is rent due?"},
        {"role": "assistant", "content": "Rent is due on the 1st."},
    ]
    assert len(history) == 2  # the caller's list was not mutated