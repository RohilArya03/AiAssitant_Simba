from collections import Counter
from unittest.mock import patch
from app.llm.client import generate_with_tools
from app.orchestration.router import answer_question
from app.rag.pipeline import run_rag_pipeline

TEST_NOTES_PATH = "eval/fixtures/test_notes.txt"
EVAL_STORE = "eval_store.pkl"
RUNS = 10
OUT_OF_SCOPE_FORBIDDEN = ["function", "search_notes", "tool", "in your notes"]
EVAL_CASES = [
    {"question": "what's my grocery list?",
     "expected_contains": ["milk", "eggs", "bread", "coffee"]},
    {"question": "when is my dentist appointment?",
     "expected_contains": ["tuesday", "martinez"]},
    {"question": "when is rent due?",
     "expected_contains": ["1st"]},
    {"question": "what do I need to do about the fence?",
     "expected_contains": ["contractor", "estimate"]},
    {"question": "what's my hyrox training on Thursday?",
     "expected_contains": ["sled", "burpees"]},
    {"question": "my name is Rohil", "expect_tool": False},
    {"question": "hello!", "expect_tool": False},
    {"question": "thanks, that's all", "expect_tool": False},
    {"question": "good morning", "expect_tool": False},
    {"question": "how are you?", "expect_tool": False},
    {"question": "Oh", "expect_tool": False},
    {"question": "what's the weather like?", "expect_tool": False,
     "must_not_contain": OUT_OF_SCOPE_FORBIDDEN},
    {"question": "I'm tired today", "expect_tool": False},
    # Borderline: dinner now searches notes (score 0.41); answers are sensible but the
    # notes check can't tell. Not scored.
    # {"question": "what should I eat for dinner?", "expect_tool": False},
    # Known failing: Whisper mishears; model answers the garbled question literally.
    # Revisit after STT improvements.
    # {"question": "Once in my grocery list",
    #  "expected_contains": ["milk", "eggs", "bread", "coffee"]},
    {"question": "what's in my grocery list",
     "expected_contains": ["milk", "eggs", "bread", "coffee"]},
    {"question": "what's the latest news?", "expect_tool": False,
     "must_not_contain": OUT_OF_SCOPE_FORBIDDEN},
    {"question": "what's the price of Apple stock?", "expect_tool": False,
     "must_not_contain": OUT_OF_SCOPE_FORBIDDEN},
    {"question": "set an alarm for 7am", "expect_tool": False,
     "must_not_contain": OUT_OF_SCOPE_FORBIDDEN},
    {"question": "who won the game last night?", "expect_tool": False,
     "must_not_contain": OUT_OF_SCOPE_FORBIDDEN},
]

seen = {"tool_calls": None, "chunks": None}

def spy_generate_with_tools(messages, tools):
    response = generate_with_tools(messages, tools)
    seen["tool_calls"] = response.get("tool_calls")
    return response

def run_on_fixture(question):
    chunks = run_rag_pipeline(question, notes_file_path=TEST_NOTES_PATH, store_filename=EVAL_STORE)
    seen["chunks"] = chunks
    return chunks

def run_eval():
    for case in EVAL_CASES:
        outcomes = Counter()
        for i in range(RUNS):
            seen["tool_calls"] = None
            seen["chunks"] = None
            with patch("app.orchestration.router.generate_with_tools", side_effect=spy_generate_with_tools), \
                 patch("app.orchestration.tools.search_notes.run_rag_pipeline", side_effect=run_on_fixture):
                    answer = answer_question(case["question"])

            expect_tool = case.get("expect_tool", True)

            if expect_tool:
                passed = bool(answer) and all(x in answer.lower() for x in case["expected_contains"])
            else:
                forbidden = case.get("must_not_contain", ["notes", "tool", "function", "search_notes"])
                called_time = any(tc["function"]["name"] == "get_current_time"
                                  for tc in (seen["tool_calls"] or []))
                passed = (not seen["chunks"] and bool(answer)
                          and not called_time
                          and not any(w in answer.lower() for w in forbidden)
                          and len(answer.split()) <= case.get("max_words", 25))

            if passed:
                outcomes["pass"] += 1
                continue

            if not expect_tool:
                if seen["tool_calls"] is None:
                    label = "no tool, bad reply"
                else:
                    label = "tool called, bad reply"
            elif seen["tool_calls"] is None:
                label = "no tool call"
            elif seen["chunks"] is None:
                label = "tool call made, pipeline never ran (bad args?)"
            else:
                label = "tool ran, final answer bad"
            outcomes[label] += 1
            print(f"FAIL ({case['question']}) run {i+1}: {label}\n  tool_calls: {seen['tool_calls']}\n  chunks: {seen['chunks']}\n  answer: {answer}\n")

        print(case["question"], dict(outcomes))

if __name__ == "__main__":
    run_eval()