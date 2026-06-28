"""
01 - Chat models: the unified interface.

One model object, always the same verbs: .invoke / .stream / .batch (+ async).
Input is a list of messages; output is always an AIMessage.
Swap the provider with the PROVIDER line below or the LC_PROVIDER env var.
"""
import os

from langchain_core.messages import SystemMessage, HumanMessage

from _models import get_model, as_text, banner

PROVIDER = os.getenv("LC_PROVIDER", "claude")  # <- "claude" or "ollama"


def main():
    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    messages = [
        SystemMessage("You are a terse assistant. One sentence max."),
        HumanMessage("What is LangChain?"),
    ]
    resp = llm.invoke(messages)

    print("\n--- as_text (the answer) ---")
    print(as_text(resp))

    print("\n--- raw .content (str on Ollama, list-of-blocks on Claude) ---")
    print(type(resp.content).__name__, "->", resp.content)

    print("\n--- usage_metadata ---")
    print(resp.usage_metadata)

    print("\n--- .batch: two prompts run concurrently ---")
    answers = llm.batch([
        [HumanMessage("Capital of Japan? One word.")],
        [HumanMessage("Capital of Brazil? One word.")],
    ])
    for a in answers:
        print("  -", as_text(a))


if __name__ == "__main__":
    main()
