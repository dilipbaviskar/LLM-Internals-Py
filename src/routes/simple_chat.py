import random

GREETINGS = {"hello", "hi", "hey", "morning", "afternoon", "evening"}


def get_random_continuation():
    continuations = [
        "Please go on.",
        "Can you tell me more about that?",
        "Tell me more.",
        "How does that make you feel?",
    ]
    return random.choice(continuations)


def get_simple_chat_response(message: str) -> str:
    message_lower = message.lower()
    words = [word.strip("!?.;,:'\"" ) for word in message_lower.split() if word.strip("!?.;,:'\"")]

    if any(greet in words for greet in GREETINGS):
        return "Hello! How can I help you today?"

    if message_lower.startswith("i feel"):
        feeling = message_lower[len("i feel") + 1:].replace(" i ", " you ")
        return f"Why do you feel {feeling}?"

    subject_index = words.index("my") + 1 if "my" in words else -1
    if 0 < subject_index < len(words):
        subject = words[subject_index]
        return f"Tell me more about your {subject}."

    if "worried" in message_lower:
        return "How long have you been worried about this?"

    return get_random_continuation()


def handle_simple_chat(body):
    message = body.get("message", "")
    response = get_simple_chat_response(message)
    words = response.split()

    events = []
    events.append({"event": "start", "data": {}, "delay": 1000})
    for word in words:
        events.append({"event": "word", "data": {"word": word}, "delay": 200})
    events.append({"event": "done", "data": {}, "delay": 0})
    return events
