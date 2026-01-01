"""
Fine-tuning script for Qwen3 model on function calling tasks.
This script uses the transformers library and QLoRA for efficient fine-tuning.
"""

import os
import json
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset


@dataclass
class ModelArguments:
    """Arguments for model configuration."""
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-7B-Instruct",
        metadata={"help": "Path to pretrained model or model identifier from huggingface.co/models"}
    )
    use_4bit: bool = field(
        default=True,
        metadata={"help": "Use 4-bit quantization for memory efficiency"}
    )
    use_lora: bool = field(
        default=True,
        metadata={"help": "Use LoRA for parameter-efficient fine-tuning"}
    )
    lora_r: int = field(
        default=64,
        metadata={"help": "LoRA attention dimension"}
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoRA alpha parameter"}
    )
    lora_dropout: float = field(
        default=0.1,
        metadata={"help": "LoRA dropout"}
    )


@dataclass
class DataArguments:
    """Arguments for data configuration."""
    train_data_path: str = field(
        default="data/train_function_calling.jsonl",
        metadata={"help": "Path to training data"}
    )
    val_data_path: Optional[str] = field(
        default="data/val_function_calling.jsonl",
        metadata={"help": "Path to validation data"}
    )
    max_seq_length: int = field(
        default=2048,
        metadata={"help": "Maximum sequence length"}
    )


@dataclass
class TrainArguments(TrainingArguments):
    """Extended training arguments."""
    output_dir: str = field(default="./checkpoints/qwen3-function-calling")
    num_train_epochs: int = field(default=3)
    per_device_train_batch_size: int = field(default=4)
    per_device_eval_batch_size: int = field(default=4)
    gradient_accumulation_steps: int = field(default=4)
    learning_rate: float = field(default=2e-4)
    weight_decay: float = field(default=0.01)
    warmup_ratio: float = field(default=0.03)
    lr_scheduler_type: str = field(default="cosine")
    logging_steps: int = field(default=10)
    save_steps: int = field(default=100)
    eval_steps: int = field(default=100)
    evaluation_strategy: str = field(default="steps")
    save_total_limit: int = field(default=3)
    fp16: bool = field(default=False)
    bf16: bool = field(default=True)
    gradient_checkpointing: bool = field(default=True)
    optim: str = field(default="paged_adamw_32bit")
    report_to: str = field(default="tensorboard")


def format_qwen3_function_calling(example: Dict[str, Any], tokenizer) -> Dict[str, str]:
    """
    Format a function calling example for Qwen3 training.

    Args:
        example: A single training example with messages and tools
        tokenizer: The tokenizer to use

    Returns:
        Formatted example with 'text' field
    """
    messages = example["messages"]
    tools = example.get("tools", [])

    # Build the conversation with function calling format
    # Qwen3 uses a special format for function calling
    conversation = []

    # Add system message
    if messages[0]["role"] == "system":
        conversation.append(f"<|im_start|>system\n{messages[0]['content']}<|im_end|>")
        start_idx = 1
    else:
        start_idx = 0

    # Add tools/functions if available
    if tools:
        tools_text = "# Tools\n\n"
        for tool in tools:
            func = tool["function"]
            tools_text += f"## {func['name']}\n\n"
            tools_text += json.dumps(func, indent=2) + "\n\n"

        conversation.append(f"<|im_start|>system\n{tools_text}<|im_end|>")

    # Add user message
    for msg in messages[start_idx:]:
        if msg["role"] == "user":
            conversation.append(f"<|im_start|>user\n{msg['content']}<|im_end|>")
        elif msg["role"] == "assistant":
            if msg.get("tool_calls"):
                # Format function call
                tool_call = msg["tool_calls"][0]  # Take first tool call
                func_call = tool_call["function"]
                func_text = json.dumps({
                    "name": func_call["name"],
                    "arguments": json.loads(func_call["arguments"]) if isinstance(func_call["arguments"], str) else func_call["arguments"]
                })
                conversation.append(f"<|im_start|>assistant\n✿FUNCTION✿: {func_text}<|im_end|>")
            elif msg["content"]:
                conversation.append(f"<|im_start|>assistant\n{msg['content']}<|im_end|>")

    # Join all parts
    formatted_text = "\n".join(conversation)

    return {"text": formatted_text}


def load_and_prepare_model(model_args: ModelArguments):
    """
    Load and prepare the model for fine-tuning.

    Args:
        model_args: Model configuration arguments

    Returns:
        Tuple of (model, tokenizer)
    """
    # Configure quantization if using 4-bit
    if model_args.use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    else:
        bnb_config = None

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=True,
        padding_side="right"
    )

    # Ensure tokenizer has pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Load model
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config if model_args.use_4bit else None,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )

    # Prepare model for k-bit training if using quantization
    if model_args.use_4bit:
        model = prepare_model_for_kbit_training(model)

    # Apply LoRA if enabled
    if model_args.use_lora:
        lora_config = LoraConfig(
            r=model_args.lora_r,
            lora_alpha=model_args.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=model_args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    return model, tokenizer


def prepare_datasets(data_args: DataArguments, tokenizer):
    """
    Load and prepare datasets for training.

    Args:
        data_args: Data configuration arguments
        tokenizer: Tokenizer for processing

    Returns:
        Tuple of (train_dataset, eval_dataset)
    """
    # Load datasets
    train_dataset = load_dataset('json', data_files=data_args.train_data_path, split='train')

    eval_dataset = None
    if data_args.val_data_path and os.path.exists(data_args.val_data_path):
        eval_dataset = load_dataset('json', data_files=data_args.val_data_path, split='train')

    # Format datasets
    train_dataset = train_dataset.map(
        lambda x: format_qwen3_function_calling(x, tokenizer),
        remove_columns=train_dataset.column_names
    )

    if eval_dataset:
        eval_dataset = eval_dataset.map(
            lambda x: format_qwen3_function_calling(x, tokenizer),
            remove_columns=eval_dataset.column_names
        )

    # Tokenize
    def tokenize_function(examples):
        result = tokenizer(
            examples["text"],
            truncation=True,
            max_length=data_args.max_seq_length,
            padding=False,
        )
        result["labels"] = result["input_ids"].copy()
        return result

    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    if eval_dataset:
        eval_dataset = eval_dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=["text"]
        )

    return train_dataset, eval_dataset


def main():
    """Main training function."""
    # Parse arguments
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    # Set seed for reproducibility
    transformers.set_seed(training_args.seed)

    # Load model and tokenizer
    print("Loading model and tokenizer...")
    model, tokenizer = load_and_prepare_model(model_args)

    # Prepare datasets
    print("Preparing datasets...")
    train_dataset, eval_dataset = prepare_datasets(data_args, tokenizer)

    print(f"Train dataset size: {len(train_dataset)}")
    if eval_dataset:
        print(f"Eval dataset size: {len(eval_dataset)}")

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True
    )

    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Train
    print("Starting training...")
    trainer.train()

    # Save final model
    print("Saving final model...")
    trainer.save_model(training_args.output_dir)
    tokenizer.save_pretrained(training_args.output_dir)

    print(f"Training complete! Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    main()
