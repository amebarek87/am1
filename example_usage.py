"""
Example usage script demonstrating the complete Qwen3 function calling workflow.
This script shows how to prepare data, train, and run inference.
"""

import json
from pathlib import Path


def example_1_create_custom_dataset():
    """Example 1: Creating a custom dataset for your own functions."""
    from prepare_function_calling_dataset import create_function_calling_example, save_dataset

    # Define custom functions for a hypothetical e-commerce application
    functions = {
        "search_products": {
            "name": "search_products",
            "description": "Search for products in the inventory",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    },
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "clothing", "books", "home"],
                        "description": "Product category"
                    },
                    "max_price": {
                        "type": "number",
                        "description": "Maximum price filter"
                    }
                },
                "required": ["query"]
            }
        },
        "add_to_cart": {
            "name": "add_to_cart",
            "description": "Add a product to shopping cart",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "Product identifier"
                    },
                    "quantity": {
                        "type": "integer",
                        "description": "Number of items"
                    }
                },
                "required": ["product_id", "quantity"]
            }
        },
        "check_order_status": {
            "name": "check_order_status",
            "description": "Check the status of an order",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "Order identifier"
                    }
                },
                "required": ["order_id"]
            }
        }
    }

    # Create training examples
    examples = []

    # Example 1: Product search
    examples.append(create_function_calling_example(
        user_query="Find me laptops under $1000",
        available_functions=[functions["search_products"], functions["add_to_cart"]],
        function_call={
            "name": "search_products",
            "arguments": {
                "query": "laptops",
                "category": "electronics",
                "max_price": 1000
            }
        }
    ))

    # Example 2: Add to cart
    examples.append(create_function_calling_example(
        user_query="Add 2 units of product ABC123 to my cart",
        available_functions=[functions["add_to_cart"], functions["search_products"]],
        function_call={
            "name": "add_to_cart",
            "arguments": {
                "product_id": "ABC123",
                "quantity": 2
            }
        }
    ))

    # Example 3: Check order
    examples.append(create_function_calling_example(
        user_query="What's the status of my order #12345?",
        available_functions=[functions["check_order_status"]],
        function_call={
            "name": "check_order_status",
            "arguments": {
                "order_id": "12345"
            }
        }
    ))

    # Save custom dataset
    Path("data").mkdir(exist_ok=True)
    save_dataset(examples, "data/custom_ecommerce.jsonl")
    print("Custom e-commerce dataset created!")


def example_2_inference_with_custom_functions():
    """Example 2: Running inference with custom function definitions."""
    from inference_function_calling import Qwen3FunctionCaller

    # Initialize the model
    model = Qwen3FunctionCaller(
        model_path="./checkpoints/qwen3-function-calling",
        base_model="Qwen/Qwen2.5-7B-Instruct"
    )

    # Define your custom functions
    custom_functions = [
        {
            "name": "book_appointment",
            "description": "Book an appointment with a healthcare provider",
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_name": {
                        "type": "string",
                        "description": "Name of the doctor"
                    },
                    "date": {
                        "type": "string",
                        "description": "Appointment date in YYYY-MM-DD format"
                    },
                    "time": {
                        "type": "string",
                        "description": "Appointment time in HH:MM format"
                    },
                    "reason": {
                        "type": "string",
                        "description": "Reason for appointment"
                    }
                },
                "required": ["doctor_name", "date", "time"]
            }
        },
        {
            "name": "check_availability",
            "description": "Check doctor's availability",
            "parameters": {
                "type": "object",
                "properties": {
                    "doctor_name": {
                        "type": "string",
                        "description": "Name of the doctor"
                    },
                    "date": {
                        "type": "string",
                        "description": "Date to check in YYYY-MM-DD format"
                    }
                },
                "required": ["doctor_name", "date"]
            }
        }
    ]

    # Test queries
    test_queries = [
        "Book an appointment with Dr. Smith on January 15th at 2:30 PM for a checkup",
        "Is Dr. Johnson available on January 20th?",
    ]

    print("\n=== Custom Function Calling Demo ===\n")
    for query in test_queries:
        print(f"User: {query}")
        result = model.generate_function_call(query, custom_functions)
        print(f"Function Call: {json.dumps(result, indent=2)}\n")
        print("-" * 50 + "\n")


def example_3_batch_inference():
    """Example 3: Processing multiple queries in batch."""
    from inference_function_calling import Qwen3FunctionCaller

    model = Qwen3FunctionCaller(
        model_path="./checkpoints/qwen3-function-calling",
        base_model="Qwen/Qwen2.5-7B-Instruct"
    )

    # Define functions
    functions = [
        {
            "name": "get_stock_price",
            "description": "Get current stock price",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Stock symbol"}
                },
                "required": ["symbol"]
            }
        },
        {
            "name": "get_company_info",
            "description": "Get company information",
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "Company name"}
                },
                "required": ["company"]
            }
        }
    ]

    # Batch of queries
    queries = [
        "What's the current price of AAPL stock?",
        "Tell me about Tesla company",
        "Get me the stock price for MSFT",
        "Give me information about Amazon",
    ]

    results = []
    print("\n=== Batch Inference Demo ===\n")
    for query in queries:
        result = model.generate_function_call(query, functions, temperature=0.3)
        results.append({
            "query": query,
            "function_call": result
        })
        print(f"Query: {query}")
        print(f"Result: {result}\n")

    # Save results
    with open("batch_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"Processed {len(queries)} queries. Results saved to batch_results.json")


def example_4_function_execution():
    """Example 4: Complete pipeline with function execution."""
    from inference_function_calling import Qwen3FunctionCaller

    model = Qwen3FunctionCaller(
        model_path="./checkpoints/qwen3-function-calling",
        base_model="Qwen/Qwen2.5-7B-Instruct"
    )

    # Define functions and their implementations
    def get_user_info(user_id: str):
        """Mock function to get user information."""
        users_db = {
            "user123": {"name": "John Doe", "email": "john@example.com", "plan": "premium"},
            "user456": {"name": "Jane Smith", "email": "jane@example.com", "plan": "basic"},
        }
        return users_db.get(user_id, {"error": "User not found"})

    def update_user_settings(user_id: str, settings: dict):
        """Mock function to update user settings."""
        return {"status": "success", "user_id": user_id, "updated": settings}

    # Function definitions
    function_defs = [
        {
            "name": "get_user_info",
            "description": "Retrieve user information by ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"}
                },
                "required": ["user_id"]
            }
        },
        {
            "name": "update_user_settings",
            "description": "Update user settings",
            "parameters": {
                "type": "object",
                "properties": {
                    "user_id": {"type": "string", "description": "User identifier"},
                    "settings": {"type": "object", "description": "Settings to update"}
                },
                "required": ["user_id", "settings"]
            }
        }
    ]

    # Function executor
    def execute_function(func_name: str, arguments: dict):
        """Execute the called function."""
        function_map = {
            "get_user_info": get_user_info,
            "update_user_settings": update_user_settings,
        }

        if func_name in function_map:
            return function_map[func_name](**arguments)
        return {"error": f"Unknown function: {func_name}"}

    # Test with execution
    query = "Get me the information for user123"

    print("\n=== Function Execution Demo ===\n")
    print(f"User Query: {query}\n")

    # Generate function call
    function_call = model.generate_function_call(query, function_defs, temperature=0.2)
    print(f"Generated Function Call: {json.dumps(function_call, indent=2)}\n")

    # Execute the function
    if function_call:
        result = execute_function(function_call["name"], function_call["arguments"])
        print(f"Function Result: {json.dumps(result, indent=2)}\n")


def main():
    """Run all examples."""
    print("=" * 60)
    print("Qwen3 Function Calling - Example Usage")
    print("=" * 60)

    examples = {
        "1": ("Create custom dataset", example_1_create_custom_dataset),
        "2": ("Inference with custom functions", example_2_inference_with_custom_functions),
        "3": ("Batch inference", example_3_batch_inference),
        "4": ("Function execution", example_4_function_execution),
    }

    print("\nAvailable examples:")
    for key, (description, _) in examples.items():
        print(f"{key}. {description}")
    print("0. Run all examples")

    choice = input("\nSelect an example to run (0-4): ").strip()

    if choice == "0":
        for description, func in examples.values():
            print(f"\n{'=' * 60}")
            print(f"Running: {description}")
            print(f"{'=' * 60}\n")
            try:
                func()
            except Exception as e:
                print(f"Error running example: {e}")
    elif choice in examples:
        description, func = examples[choice]
        print(f"\nRunning: {description}\n")
        func()
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
