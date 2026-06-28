"""
06 - Tool calling: let the model call your Python functions.

Define tools with @tool, attach them with .bind_tools(), then run the loop:
model emits tool calls -> you execute them -> feed results back -> model answers.
This manual loop is the foundation of agents (and what LangGraph automates).
"""
import os

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage

from _models import get_model, as_text, banner

PROVIDER = os.getenv("LC_PROVIDER", "claude")


@tool
def celsius_to_fahrenheit(celsius: float) -> float:
    """Convert a temperature from Celsius to Fahrenheit."""
    return celsius * 9 / 5 + 32


@tool
def add(a: float, b: float) -> float:
    """Add two numbers and return the sum."""
    return a + b


def main():
    llm = get_model(PROVIDER)
    banner(PROVIDER, llm)

    tools = [celsius_to_fahrenheit, add]
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages = [HumanMessage("What is 21 degrees Celsius in Fahrenheit, then add 4?")]

    # Manual agentic loop: model -> tool calls -> results -> model -> ...
    for step in range(5):
        ai = llm_with_tools.invoke(messages)
        messages.append(ai)

        if not ai.tool_calls:
            break

        print(f"\n--- step {step}: model requested {len(ai.tool_calls)} tool call(s) ---")
        for call in ai.tool_calls:
            result = tools_by_name[call["name"]].invoke(call["args"])
            print(f"  {call['name']}({call['args']}) = {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    print("\n--- final answer ---")
    print(as_text(messages[-1]))
    print("\n(LangGraph's prebuilt agent automates exactly this loop -- see Part 3.)")


if __name__ == "__main__":
    main()
