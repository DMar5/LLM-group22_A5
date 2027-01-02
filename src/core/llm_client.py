
class LLMClient:
    "Shared interface for LLM clients, to be implemented"
    "It sends prompt to the model and returns its response"
    def __init__(self, generation_pipeline):
        pass

    # messages is a list of dicts with keys "role" and "content"
    def chat(self, messages: list[dict[str, str]]) -> str:
        "Sends a conversation to the model and returns the model's response"
        return ""