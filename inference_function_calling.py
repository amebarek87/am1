"""
Inference script for Qwen3 function calling model.
This script loads the fine-tuned model and demonstrates function calling capabilities.
"""

import json
import torch
from typing import List, Dict, Any, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class Qwen3FunctionCaller:
    """Wrapper class for Qwen3 function calling inference."""

    def __init__(
        self,
        model_path: str,
        base_model: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize the function calling model.

        Args:
            model_path: Path to the fine-tuned model checkpoint
            base_model: Base model name (if using LoRA adapter)
            device: Device to run inference on
        """
        self.device = device
        print(f"Loading model from {model_path}...")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )

        # Try to load as full model first, then as LoRA adapter
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            print("Loaded full fine-tuned model")
        except Exception as e:
            print(f"Loading as LoRA adapter... (Error: {e})")
            # Load base model
            self.model = AutoModelForCausalLM.from_pretrained(
                base_model,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            # Load LoRA adapter
            self.model = PeftModel.from_pretrained(self.model, model_path)
            print("Loaded LoRA adapter on base model")

        self.model.eval()

    def build_prompt(
        self,
        user_query: str,
        functions: List[Dict[str, Any]],
        system_prompt: str = "You are a helpful assistant with access to functions. Use them when appropriate."
    ) -> str:
        """
        Build a properly formatted prompt for function calling.

        Args:
            user_query: The user's question or request
            functions: List of available function definitions
            system_prompt: System prompt for the model

        Returns:
            Formatted prompt string
        """
        conversation = []

        # Add system message
        conversation.append(f"<|im_start|>system\n{system_prompt}<|im_end|>")

        # Add tools/functions
        if functions:
            tools_text = "# Tools\n\n"
            for func in functions:
                tools_text += f"## {func['name']}\n\n"
                tools_text += json.dumps(func, indent=2) + "\n\n"

            conversation.append(f"<|im_start|>system\n{tools_text}<|im_end|>")

        # Add user query
        conversation.append(f"<|im_start|>user\n{user_query}<|im_end|>")

        # Add assistant start token
        conversation.append("<|im_start|>assistant\n")

        return "\n".join(conversation)

    def generate_function_call(
        self,
        user_query: str,
        functions: List[Dict[str, Any]],
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> Optional[Dict[str, Any]]:
        """
        Generate a function call based on the user query and available functions.

        Args:
            user_query: The user's question or request
            functions: List of available function definitions
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter

        Returns:
            Dictionary with function name and arguments, or None if no function call
        """
        # Build prompt
        prompt = self.build_prompt(user_query, functions)

        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:],
            skip_special_tokens=False
        )

        # Parse function call
        return self._parse_function_call(generated_text)

    def _parse_function_call(self, generated_text: str) -> Optional[Dict[str, Any]]:
        """
        Parse the generated text to extract function call.

        Args:
            generated_text: Generated text from the model

        Returns:
            Parsed function call or None
        """
        # Look for function call marker
        if "✿FUNCTION✿:" in generated_text:
            try:
                # Extract JSON after the marker
                func_start = generated_text.index("✿FUNCTION✿:") + len("✿FUNCTION✿:")
                func_end = generated_text.find("<|im_end|>", func_start)
                if func_end == -1:
                    func_end = len(generated_text)

                func_json = generated_text[func_start:func_end].strip()
                function_call = json.loads(func_json)

                return function_call
            except (json.JSONDecodeError, ValueError) as e:
                print(f"Error parsing function call: {e}")
                print(f"Generated text: {generated_text}")
                return None

        return None

    def chat(
        self,
        user_query: str,
        functions: List[Dict[str, Any]],
        execute_functions: bool = False,
        function_executor: Optional[callable] = None
    ) -> str:
        """
        Interactive chat with function calling support.

        Args:
            user_query: The user's question or request
            functions: List of available function definitions
            execute_functions: Whether to actually execute the functions
            function_executor: Optional function to execute the called function

        Returns:
            Response string
        """
        function_call = self.generate_function_call(user_query, functions)

        if function_call:
            response = f"Function Call: {function_call['name']}\n"
            response += f"Arguments: {json.dumps(function_call['arguments'], indent=2)}\n"

            if execute_functions and function_executor:
                result = function_executor(function_call['name'], function_call['arguments'])
                response += f"\nFunction Result: {result}"

            return response
        else:
            return "No function call generated."


def example_weather_function(location: str, unit: str = "fahrenheit") -> Dict[str, Any]:
    """Example weather function implementation."""
    return {
        "location": location,
        "temperature": 72,
        "unit": unit,
        "condition": "sunny",
        "humidity": 45
    }


def example_calculator_function(operation: str, a: float, b: float) -> float:
    """Example calculator function implementation."""
    operations = {
        "add": lambda x, y: x + y,
        "subtract": lambda x, y: x - y,
        "multiply": lambda x, y: x * y,
        "divide": lambda x, y: x / y if y != 0 else "Error: Division by zero"
    }
    return operations.get(operation, lambda x, y: "Error: Unknown operation")(a, b)


def function_executor(name: str, arguments: Dict[str, Any]) -> Any:
    """Execute a function by name with given arguments."""
    function_map = {
        "get_weather": lambda args: example_weather_function(**args),
        "calculate": lambda args: example_calculator_function(**args),
    }

    if name in function_map:
        return function_map[name](arguments)
    else:
        return f"Error: Function {name} not found"


def main():
    """Main function demonstrating inference."""
    import argparse

    parser = argparse.ArgumentParser(description="Qwen3 Function Calling Inference")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./checkpoints/qwen3-function-calling",
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Base model name"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    args = parser.parse_args()

    # Initialize model
    model = Qwen3FunctionCaller(
        model_path=args.model_path,
        base_model=args.base_model
    )

    # Define available functions
    functions = [
        {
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
        },
        {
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
    ]

    if args.interactive:
        print("\n=== Interactive Function Calling Demo ===")
        print("Type 'quit' to exit\n")

        while True:
            user_query = input("User: ").strip()
            if user_query.lower() in ["quit", "exit", "q"]:
                break

            response = model.chat(
                user_query,
                functions,
                execute_functions=True,
                function_executor=function_executor
            )
            print(f"\nAssistant: {response}\n")
    else:
        # Run example queries
        test_queries = [
            "What's the weather in New York?",
            "Calculate 15 times 23",
            "What's the temperature in London in Celsius?",
            "What is 100 divided by 4?",
        ]

        print("\n=== Function Calling Demo ===\n")
        for query in test_queries:
            print(f"User: {query}")
            response = model.chat(
                query,
                functions,
                execute_functions=True,
                function_executor=function_executor
            )
            print(f"Assistant: {response}\n")
            print("-" * 50 + "\n")


if __name__ == "__main__":
    main()
