from smolagents import CodeAgent, OpenAIServerModel, tool
from duckduckgo_search import DDGS

@tool
def web_search(query: str) -> str:
    """
    Searches the internet for relevant information.

    Args:
        query: The search query.
    """

    results = DDGS().text(query, max_results=3)

    output = ""

    for result in results:
        output += result["body"] + "\n"

    return output

@tool
def calculator(a : float, b : float, operation : str) -> float:
    """
    Performs an arithmetic operation on two numbers.

    Args:
        a: The first number.
        b: The second number.
        operation: One of addition, subtraction, multiply or division.
    """
    if operation == "multiply":
        return a * b
    if operation == "addition":
        return a + b
    if operation == "subtraction":
        return a - b
    if operation == "division":
        try:
            return a / b
        except ZeroDivisionError:
            return "Denominator can't be 0"
    return "Error: Invalid operation"

model = OpenAIServerModel(
    model_id="qwen2.5-coder:3b",
    api_base="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.8
)


agent = CodeAgent(
    tools=[calculator,web_search],
    model=model,
    max_steps=5,
    verbosity_level=1
)

while True:
    query = input("You: ")

    if query.lower() == "exit":
        break

    result = agent.run(query)
    print("Agent:", result)

