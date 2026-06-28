"""
02 - Prompt templates: parameterized, reusable prompts.

A ChatPromptTemplate is itself a Runnable: .invoke fills the {slots} and returns
messages, ready to hand to a model -- or to pipe into a chain (example 03).
"""
import os

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from _models import get_model, as_text, banner

PROVIDER = os.getenv("LC_PROVIDER", "claude")


def main():
    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a translator. Reply with ONLY the translation."),
        ("human", "Translate to {language}: {text}"),
    ])

    filled = prompt.invoke({"language": "French", "text": "Good morning"})
    print("\n--- filled prompt (messages) ---")
    for m in filled.messages:
        print(f"  [{m.type}] {m.content}")

    print("\n--- model output ---")
    print(as_text(llm.invoke(filled)))

    # MessagesPlaceholder: a slot for a LIST of prior messages.
    # This is how conversation history gets injected (used in example 09).
    chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are helpful and concise."),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])
    msgs = chat_prompt.invoke({
        "history": [
            HumanMessage("My name is Sam."),
            AIMessage("Nice to meet you, Sam."),
        ],
        "input": "What is my name?",
    })
    print("\n--- prompt with injected history ---")
    print(as_text(llm.invoke(msgs)))


if __name__ == "__main__":
    main()
