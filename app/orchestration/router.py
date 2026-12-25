import pkgutil
import importlib
import logging
import json
import re
from typing import Optional
import app.orchestration.tools as tools_package
from app.llm.client import generate, generate_with_tools, ModelServingError
from app.orchestration.tools.search_notes import NO_RELEVANT_NOTES_FOUND

TOOLS = []
TOOL_FUNCTIONS = {}
TOOL_DEFINITIONS = {}

TOOL_DECISION_PROMPT = (
    "You are Simba, a personal voice assistant. "
    "Use the search_notes tool for anything the user has written down or saved, "
    "such as grocery lists, appointments, bills and due dates, reminders, or recipes. "
    "Use the get_current_time tool only when the user asks for the current time or date. "
    "For greetings, thanks, goodbyes, small talk, and statements the user makes about themselves, "
    "do not use any tool: reply directly with a short, friendly answer. "
    "Use the conversation so far to answer questions about what the user has already told you. "
    "Reply in one or two short sentences, under 20 words in total, as if spoken aloud. Never mention tools or functions. "
    "Do not end your reply with a follow-up question unless the message is unclear. "
    "Right now you can only search the user's saved notes and tell the current time or date. "
    "If the user asks for something else, like controlling a device or looking up live information, say briefly that you can't do that yet, and don't mention notes, tools or searching. "
    "If the message is unclear or just a single word, reply with a short friendly prompt like asking what they need, and don't use a tool. "
)

for _, module_name, _ in pkgutil.iter_modules(tools_package.__path__):
    module = importlib.import_module(f"app.orchestration.tools.{module_name}")
    
    tool_def = getattr(module, "TOOL_DEFINITION", None)
    tool_execute = getattr(module, "execute", None)
    
    if tool_def is not None and tool_execute is not None:
        TOOLS.append(tool_def)
        TOOL_FUNCTIONS[tool_def["function"]["name"]] = tool_execute
        TOOL_DEFINITIONS[tool_def["function"]["name"]] = tool_def

def build_synthesis_messages(question: str, results: list, history: list = None) -> list:
    """
    Build a list of messages for the model to synthesize a final answer.
    """
    system_prompt = "The notes belong to the user. Answer the question based on the provided notes. " \
    "Do not say you can not access the notes and do not ask for more details when the answer is in the notes. " \
    "If the notes do not have the information needed, check history and if that does not have it, say so. " \
    "If the user's message is not a question about the notes, ignore the notes and just respond naturally."  # your instruction text
    notes = "\n".join(results)     # all results as one string
    user_prompt = f"Notes:\n{notes}\n\nQuestion: {question}"

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history or [])
    messages.append({"role": "user", "content": user_prompt})
    return messages

def extract_text_tool_call(content: str) -> Optional[dict]:
    cleaned = content.replace("\\'", "'")  # model wrote \' which is invalid JSON
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        name_match = re.search(r'"name"\s*:\s*"([^"]+)"', cleaned)
        if name_match and name_match.group(1) in TOOL_FUNCTIONS:
            return {"function": {"name": name_match.group(1), "arguments": {}}}
        return None

    if not isinstance(parsed, dict):
        return None
    name = parsed.get("name")
    parameters = parsed.get("parameters")
    if name not in TOOL_FUNCTIONS or not isinstance(parameters, dict):
        return None

    return {"function": {"name": name, "arguments": parameters}}

def execute_tool_call(tool_call: dict) -> str:
    """
    Run a registered tool call and return the tool output as a string.
    """
    tool_name = tool_call["function"]["name"]
    tool_args = tool_call["function"]["arguments"]
    
    if tool_name not in TOOL_FUNCTIONS:
        return f"(Tool '{tool_name}' is not available.)"
    try:
        tool_result = TOOL_FUNCTIONS[tool_name](**tool_args)
        return "\n".join(tool_result)
    except Exception as e:
        logging.exception(f"Error executing tool {tool_name}: {str(e)}")
        return f"Error executing tool {tool_name}: {str(e)}"



def answer_question(question: str, history: Optional[list] = None) -> str:
    """
    Ask the model a question, run any required tool calls, and return the final answer.
    """

    messages = [{"role": "system", "content": TOOL_DECISION_PROMPT}] + list(history or []) + [{"role": "user", "content": question}]
    base_messages = messages.copy()
    
    try:
        response = generate_with_tools(messages, TOOLS)
    except ModelServingError as e:
        return f"Sorry, I'm having trouble right now: {e}"

    if "tool_calls" not in response:
        text_call = extract_text_tool_call(response.get("content", ""))
        if text_call:
            response["tool_calls"] = [text_call]

    filetered_tool_calls = []
    for tool_call in response.get("tool_calls", []):
        tool_name = tool_call["function"]["name"]
        if tool_name == "get_current_time" and not is_time_question(question):
            continue
        filetered_tool_calls.append(tool_call)

    if response.get("tool_calls") and not filetered_tool_calls:
        try:
            return generate(messages)
        except ModelServingError as e:
            return f"Sorry, I'm having trouble right now: {e}"

    if filetered_tool_calls:                                   # A
        response["tool_calls"] = filetered_tool_calls
    messages.append(response)

    if not response.get("tool_calls"):
        return response.get("content", "")
    
    if "tool_calls" in response:
        any_needs_synthesis = False
        collected_results = []  # <-- new: track every result, not just the last one
        
        for tool_call in response["tool_calls"]:
            tool_name = tool_call["function"]["name"]
            if TOOL_DEFINITIONS.get(tool_name, {}).get("use_original_question"):
                tool_call["function"]["arguments"]["question"] = question
            result = execute_tool_call(tool_call)
            messages.append({"role": "tool", "content": result})
            collected_results.append(result)  # <-- new

            if TOOL_DEFINITIONS.get(tool_name, {}).get("needs_synthesis", True):
                any_needs_synthesis = True
        if collected_results and all(res == NO_RELEVANT_NOTES_FOUND for res in collected_results):
            try:
                return generate(base_messages)
            except ModelServingError as e:
                return f"Sorry, I'm having trouble right now: {e}"
        if any_needs_synthesis:
            try:
                final_response = generate(build_synthesis_messages(question, collected_results, history))
                return final_response
            except ModelServingError as e:
                return f"Sorry, I'm having trouble right now: {e}"
        else:
            # If no tool calls need synthesis, return the concatenated results
            return "\n".join(collected_results)
    else:
        return response["content"]


def is_time_question(question: str) -> bool:
    question_lower = question.lower()
    time_patterns = [
        r"\bwhat time\b",
        r"\bthe time\b",
        r"\bthe date\b",
        r"\bwhat day\b",
        r"\bwhat date\b",
        r"\bwhat(?:'s| is) the day\b",
        r"\btoday's date\b"
    ]
    for pattern in time_patterns:
        if re.search(pattern, question_lower):
            return True
    return False