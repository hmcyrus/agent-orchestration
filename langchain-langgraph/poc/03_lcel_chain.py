"""
03 - LCEL: compose prompt | model | parser with the | operator.

Every block is a Runnable, so the composed chain inherits the whole interface:
.invoke / .stream / .batch / async / .with_retry / .with_fallbacks -- for free.
"""
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

from _models import get_model, banner

PROVIDER = os.getenv("LC_PROVIDER", "claude")


def main():
    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    prompt = ChatPromptTemplate.from_template(
        "Translate to {language}. Reply with only the translation: {text}"
    )

    # dict -> messages -> AIMessage -> str
    chain = prompt | llm | StrOutputParser()

    print("\n--- invoke ---")
    print(chain.invoke({"language": "French", "text": "Good morning"}))

    print("\n--- batch (concurrent, for free) ---")
    print(chain.batch([
        {"language": "German", "text": "Thank you"},
        {"language": "Spanish", "text": "Thank you"},
    ]))

    # RunnableParallel: fan out to several branches at once.
    fan_out = RunnableParallel(
        in_language=prompt | llm | StrOutputParser(),
        in_italian=ChatPromptTemplate.from_template(
            "Say this in Italian, only the translation: {text}"
        ) | llm | StrOutputParser(),
    )
    print("\n--- RunnableParallel (two branches at once) ---")
    print(fan_out.invoke({"language": "French", "text": "Good night"}))

    # Bonus: a cross-provider fallback in one line --
    #   robust = (prompt | claude | StrOutputParser()).with_fallbacks(
    #       [prompt | qwen | StrOutputParser()])


if __name__ == "__main__":
    main()
