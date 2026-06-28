"""
05 - Streaming: token-by-token output. Same .stream() API on both providers.

`.stream()` yields chunks as they arrive. Through a StrOutputParser the chunks
are plain strings; off the model directly they are AIMessageChunks.
"""
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from _models import get_model, as_text, banner

PROVIDER = os.getenv("LC_PROVIDER", "claude")


def main():
    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    prompt = ChatPromptTemplate.from_template("Write a 4-line poem about {topic}.")
    chain = prompt | llm | StrOutputParser()

    print("\n--- stream a chain (plain string chunks) ---")
    for chunk in chain.stream({"topic": "the sea"}):
        print(chunk, end="", flush=True)
    print()

    print("\n--- stream the model directly (AIMessageChunk) ---")
    # With Claude thinking on, early chunks may be thinking deltas; as_text()
    # returns only the answer-text deltas, so those come through as "".
    for chunk in llm.stream("Count slowly from 1 to 5, one number per line."):
        print(as_text(chunk), end="", flush=True)
    print()


if __name__ == "__main__":
    main()
