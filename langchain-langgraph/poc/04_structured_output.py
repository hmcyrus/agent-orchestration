"""
04 - Structured output: get a validated object instead of text.

.with_structured_output(Schema) returns a runnable that yields instances of
Schema. Claude enforces it via tool-calling/structured-output; Ollama via its
JSON-schema `format`. Same LangChain call, provider-native enforcement.
"""
import os

from pydantic import BaseModel, Field

from _models import get_model, banner

PROVIDER = os.getenv("LC_PROVIDER", "claude")


class Sentiment(BaseModel):
    """Sentiment of a customer message."""
    label: str = Field(description="one of: positive, negative, neutral")
    confidence: float = Field(description="0.0 to 1.0")


class Person(BaseModel):
    """A person mentioned in text."""
    name: str
    age: int | None = Field(default=None, description="age in years, if stated")
    email: str | None = Field(default=None, description="email, if stated")


def main():
    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    sentiment_llm = llm.with_structured_output(Sentiment)
    s = sentiment_llm.invoke("The product broke on day two. Very disappointed.")
    print("\n--- Sentiment ---")
    print(repr(s))
    print("label:", s.label, " confidence:", s.confidence)

    person_llm = llm.with_structured_output(Person)
    p = person_llm.invoke("Reach Jane Doe (jane@co.com), she's 34, about the demo.")
    print("\n--- Person ---")
    print(repr(p))

    # Note: a 4B local model is less reliable at strict schemas than Sonnet.
    # If Ollama returns odd values, that's expected -- keep local schemas small.


if __name__ == "__main__":
    main()
