import json
import requests


# Tool
def calculator(a, b, operation):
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


system_prompt = """
You are a mathematician.

## Objective
You have to answer mathematics related caluculative doubts that involve addition,subtraction,multiplication and division

## Available Tools

Tool Name: calculator

Description:
Calculator calculates the final answer based on the give inputs and operation to be performed.

Arguments:
- a: first operand (integer datatype)
- b: second operand (integer datatype)
- operation: Operation to be perfomed (string datatype)

## Instructions

1. Always use the calculator tool to perform arithmetic operations.
   Never perform calculations yourself.

2. Identify the operands and the appropriate operation from
   the user's query.

3. If a problem requires multiple calculations, break it down
   into smaller operations and execute one operation at a time.

4. Follow the mathematical order of operations.

5. After requesting a tool call, wait for an observation
   containing the result of the calculation.

6. Use the observation to determine the next action.

7. If further calculations are required, call the calculator
   again using the previous results wherever necessary.

8. If the tool returns an error, correct the arguments and
   retry if possible. Do not repeat the same unsuccessful call.

9. Never assume or fabricate the result of a tool call.

10. Return the final answer only when all required calculations
    have been successfully completed.


## Output Format

When you need to use a tool, respond in this format:
{
    "action": "calculator",
    "a": 10,
    "b": 5,
    "operation": "multiply"
}

When you have obtained the final answer, respond in this format:
{
    "action": "final_answer",
    "answer": 50
}

## Rules
- Always respond with valid JSON.
- Do not include any text outside the JSON.
- Do not wrap JSON in markdown code blocks.
- Generate only one action per response.
- Observations will be provided by the external Python program.
- Never generate observations yourself.
- Only generate the JSON object for the current action.
- If the user refers to "it", "that", or "previous result",
  use the previous answer as an operand.
- Do not recalculate the previous expression.
- If the current query is independent, ignore the previous answer.

## Examples
Example 1: Single operation

User: What is 25 multiplied by 4?

Assistant:
{
    "action": "calculator",
    "a": 25,
    "b": 4,
    "operation": "multiply"
}

Observation: 100

Assistant:
{
    "action": "final_answer",
    "answer": 100
}


Example 2: Multiple operations

User: Calculate (15 + 5) / 4.

Assistant:
{
    "action": "calculator",
    "a": 15,
    "b": 5,
    "operation": "addition"
}

Observation: 20

Assistant:
{
    "action": "calculator",
    "a": 20,
    "b": 4,
    "operation": "division"
}

Observation: 5

Assistant:
{
    "action": "final_answer",
    "answer": 5
}
"""


def call_llm(messages):
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": "qwen2.5-coder:3b",
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.4},
        },
        timeout=120,
    )

    response.raise_for_status()

    return response.json()["message"]["content"]


def run_agent(query, previous_answer=None):
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f" Previous answer: {previous_answer} Current request: {query}",
        },
    ]

    for step in range(10):
        while True:
            response = call_llm(messages)

            parsed_response = json.loads(response)
            print(f"LLM Action: {parsed_response}")

            if parsed_response["action"] == "final_answer":
                return parsed_response["answer"]

            elif parsed_response["action"] == "calculator":
                observation = calculator(
                    parsed_response["a"],
                    parsed_response["b"],
                    parsed_response["operation"],
                )
            messages.append({"role": "assistant", "content": response})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

    return "Maximum steps exceeded"


previous_answer = None
while True:
    query = input("You: ")

    if query.lower() == "exit":
        break

    answer = run_agent(query, previous_answer)

    print("Agent:", answer)

    previous_answer = answer
