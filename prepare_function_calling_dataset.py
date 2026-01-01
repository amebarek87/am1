"""
Dataset preparation script for Qwen3 function calling fine-tuning.
This script creates a dataset in the format required for training Qwen3 models on function calling tasks.
"""

import json
from typing import List, Dict, Any
from pathlib import Path


def create_function_calling_example(
    user_query: str,
    available_functions: List[Dict[str, Any]],
    function_call: Dict[str, Any],
    system_prompt: str = "You are a helpful assistant with access to functions. Use them when appropriate."
) -> Dict[str, Any]:
    """
    Create a single function calling training example in Qwen3 format.

    Args:
        user_query: The user's question or request
        available_functions: List of function definitions available to the model
        function_call: The expected function call (name and arguments)
        system_prompt: System prompt for the model

    Returns:
        A formatted training example
    """
    # Format functions as tool definitions
    tools = []
    for func in available_functions:
        tools.append({
            "type": "function",
            "function": func
        })

    # Create the conversation
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": f"call_{hash(function_call['name']) % 10000}",
                "type": "function",
                "function": {
                    "name": function_call["name"],
                    "arguments": json.dumps(function_call["arguments"])
                }
            }]
        }
    ]

    return {
        "messages": messages,
        "tools": tools
    }


def create_sample_dataset() -> List[Dict[str, Any]]:
    """
    Create a sample function calling dataset with various examples.

    Returns:
        List of training examples
    """
    # Define some sample functions
    weather_function = {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "The city and state, e.g. San Francisco, CA"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "The temperature unit"
                }
            },
            "required": ["location"]
        }
    }

    calculator_function = {
        "name": "calculate",
        "description": "Perform mathematical calculations",
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The mathematical operation to perform"
                },
                "a": {
                    "type": "number",
                    "description": "First number"
                },
                "b": {
                    "type": "number",
                    "description": "Second number"
                }
            },
            "required": ["operation", "a", "b"]
        }
    }

    search_function = {
        "name": "search_database",
        "description": "Search a database for information",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                },
                "filters": {
                    "type": "object",
                    "description": "Optional filters for the search"
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return"
                }
            },
            "required": ["query"]
        }
    }

    email_function = {
        "name": "send_email",
        "description": "Send an email to a recipient",
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Email address of the recipient"
                },
                "subject": {
                    "type": "string",
                    "description": "Email subject"
                },
                "body": {
                    "type": "string",
                    "description": "Email body content"
                }
            },
            "required": ["to", "subject", "body"]
        }
    }

    # Create training examples
    examples = []

    # Weather examples
    examples.append(create_function_calling_example(
        user_query="What's the weather like in New York?",
        available_functions=[weather_function, calculator_function],
        function_call={
            "name": "get_weather",
            "arguments": {"location": "New York, NY"}
        }
    ))

    examples.append(create_function_calling_example(
        user_query="Can you tell me the temperature in London in Celsius?",
        available_functions=[weather_function],
        function_call={
            "name": "get_weather",
            "arguments": {"location": "London, UK", "unit": "celsius"}
        }
    ))

    # Calculator examples
    examples.append(create_function_calling_example(
        user_query="What is 15 multiplied by 23?",
        available_functions=[calculator_function, weather_function],
        function_call={
            "name": "calculate",
            "arguments": {"operation": "multiply", "a": 15, "b": 23}
        }
    ))

    examples.append(create_function_calling_example(
        user_query="Calculate 100 divided by 4",
        available_functions=[calculator_function],
        function_call={
            "name": "calculate",
            "arguments": {"operation": "divide", "a": 100, "b": 4}
        }
    ))

    # Search examples
    examples.append(create_function_calling_example(
        user_query="Find all customers who purchased in the last month",
        available_functions=[search_function],
        function_call={
            "name": "search_database",
            "arguments": {
                "query": "customers with purchases in last month",
                "limit": 50
            }
        }
    ))

    # Email examples
    examples.append(create_function_calling_example(
        user_query="Send an email to john@example.com with subject 'Meeting Tomorrow' and tell him the meeting is at 3 PM",
        available_functions=[email_function, search_function],
        function_call={
            "name": "send_email",
            "arguments": {
                "to": "john@example.com",
                "subject": "Meeting Tomorrow",
                "body": "The meeting is scheduled for 3 PM tomorrow."
            }
        }
    ))

    # Multi-function availability examples
    examples.append(create_function_calling_example(
        user_query="What's 25 plus 37?",
        available_functions=[calculator_function, weather_function, search_function],
        function_call={
            "name": "calculate",
            "arguments": {"operation": "add", "a": 25, "b": 37}
        }
    ))

    return examples


def save_dataset(examples: List[Dict[str, Any]], output_path: str = "function_calling_dataset.jsonl"):
    """
    Save the dataset in JSONL format (one JSON object per line).

    Args:
        examples: List of training examples
        output_path: Path to save the dataset
    """
    output_file = Path(output_path)
    with output_file.open('w', encoding='utf-8') as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')

    print(f"Dataset saved to {output_path}")
    print(f"Total examples: {len(examples)}")


def main():
    """Main function to create and save the dataset."""
    print("Creating function calling dataset for Qwen3...")

    # Create sample dataset
    examples = create_sample_dataset()

    # Save training dataset
    save_dataset(examples, "data/train_function_calling.jsonl")

    # Create a smaller validation set (reusing some examples for demo)
    val_examples = examples[:2]  # In practice, use different examples
    save_dataset(val_examples, "data/val_function_calling.jsonl")

    print("\nDataset creation complete!")
    print("You can add more examples by extending the create_sample_dataset() function")
    print("or by creating your own examples using create_function_calling_example()")


if __name__ == "__main__":
    # Create data directory if it doesn't exist
    Path("data").mkdir(exist_ok=True)
    main()
