# Qwen3 Function Calling Fine-tuning

This repository contains a complete pipeline for fine-tuning Qwen3 (Qwen2.5) models on function calling tasks using QLoRA for efficient training.

## Overview

Fine-tuning Qwen3 models for function calling enables the model to:
- Understand when to use available functions/tools
- Generate properly formatted function calls with correct parameters
- Parse natural language queries into structured API calls

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Inference](#inference)
- [File Structure](#file-structure)
- [Advanced Usage](#advanced-usage)
- [Troubleshooting](#troubleshooting)

## Requirements

### Hardware
- **Minimum**: 1x GPU with 24GB VRAM (RTX 3090/4090, A5000)
- **Recommended**: 1x A100 40GB or better
- **Memory**: With 4-bit quantization, Qwen2.5-7B needs ~12-16GB VRAM

### Software
- Python 3.10+
- CUDA 11.8+ or 12.1+
- PyTorch 2.1+

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd am1
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install flash-attention for better performance:
```bash
pip install flash-attn --no-build-isolation
```

## Quick Start

### 1. Generate Sample Dataset

```bash
python prepare_function_calling_dataset.py
```

This creates sample training data in `data/train_function_calling.jsonl` and `data/val_function_calling.jsonl`.

### 2. Train the Model

```bash
bash train.sh
```

Or run directly:
```bash
python train_qwen3_function_calling.py \
    --model_name_or_path "Qwen/Qwen2.5-7B-Instruct" \
    --train_data_path "data/train_function_calling.jsonl" \
    --output_dir "./checkpoints/qwen3-function-calling"
```

### 3. Run Inference

```bash
# Non-interactive mode (runs example queries)
python inference_function_calling.py \
    --model_path "./checkpoints/qwen3-function-calling"

# Interactive mode
python inference_function_calling.py \
    --model_path "./checkpoints/qwen3-function-calling" \
    --interactive
```

## Dataset Preparation

### Dataset Format

The training data uses JSONL format where each line contains:

```json
{
  "messages": [
    {"role": "system", "content": "System prompt"},
    {"role": "user", "content": "User query"},
    {
      "role": "assistant",
      "content": null,
      "tool_calls": [{
        "id": "call_123",
        "type": "function",
        "function": {
          "name": "function_name",
          "arguments": "{\"param\": \"value\"}"
        }
      }]
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "function_name",
        "description": "Function description",
        "parameters": { /* JSON Schema */ }
      }
    }
  ]
}
```

### Creating Custom Datasets

1. Edit `prepare_function_calling_dataset.py`:
   - Define your functions in JSON Schema format
   - Add training examples using `create_function_calling_example()`
   - Run the script to generate the dataset

2. Example function definition:
```python
my_function = {
    "name": "my_custom_function",
    "description": "What the function does",
    "parameters": {
        "type": "object",
        "properties": {
            "param1": {
                "type": "string",
                "description": "Parameter description"
            }
        },
        "required": ["param1"]
    }
}
```

3. Example training example:
```python
example = create_function_calling_example(
    user_query="Your question here",
    available_functions=[my_function],
    function_call={
        "name": "my_custom_function",
        "arguments": {"param1": "value"}
    }
)
```

## Training

### Training Configuration

Edit `config_training.yaml` to customize training parameters:

```yaml
model:
  name_or_path: "Qwen/Qwen2.5-7B-Instruct"  # or Qwen2.5-3B-Instruct
  use_4bit: true
  use_lora: true
  lora_r: 64
  lora_alpha: 16

training:
  num_train_epochs: 3
  per_device_train_batch_size: 4
  learning_rate: 2.0e-4
```

### Key Training Parameters

- **Learning Rate**: 2e-4 works well for most cases
- **Epochs**: 3-5 epochs for small datasets, 1-2 for large datasets
- **Batch Size**: Adjust based on GPU memory
- **LoRA Rank**: Higher rank (64-128) for complex tasks, lower (16-32) for simple tasks

### Multi-GPU Training

```bash
torchrun --nproc_per_node=4 train_qwen3_function_calling.py \
    --model_name_or_path "Qwen/Qwen2.5-7B-Instruct" \
    --train_data_path "data/train_function_calling.jsonl" \
    --output_dir "./checkpoints/qwen3-function-calling"
```

### Monitoring Training

View training progress with TensorBoard:
```bash
tensorboard --logdir ./checkpoints/qwen3-function-calling
```

## Inference

### Python API

```python
from inference_function_calling import Qwen3FunctionCaller

# Initialize model
model = Qwen3FunctionCaller(
    model_path="./checkpoints/qwen3-function-calling",
    base_model="Qwen/Qwen2.5-7B-Instruct"
)

# Define functions
functions = [
    {
        "name": "get_weather",
        "description": "Get weather for a location",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            },
            "required": ["location"]
        }
    }
]

# Generate function call
result = model.generate_function_call(
    "What's the weather in Paris?",
    functions
)

print(result)
# Output: {'name': 'get_weather', 'arguments': {'location': 'Paris, France'}}
```

### Command Line

```bash
# Run example queries
python inference_function_calling.py --model_path ./checkpoints/qwen3-function-calling

# Interactive mode
python inference_function_calling.py \
    --model_path ./checkpoints/qwen3-function-calling \
    --interactive
```

## File Structure

```
am1/
├── prepare_function_calling_dataset.py  # Dataset generation script
├── train_qwen3_function_calling.py     # Training script
├── inference_function_calling.py       # Inference script
├── config_training.yaml                # Training configuration
├── train.sh                            # Training bash script
├── requirements.txt                    # Python dependencies
├── data/
│   ├── train_function_calling.jsonl   # Training data
│   └── val_function_calling.jsonl     # Validation data
├── checkpoints/
│   └── qwen3-function-calling/        # Model checkpoints
└── logs/                              # Training logs
```

## Advanced Usage

### Using Smaller Models

For faster training or limited GPU memory:
```bash
python train_qwen3_function_calling.py \
    --model_name_or_path "Qwen/Qwen2.5-3B-Instruct" \
    --output_dir "./checkpoints/qwen3-3b-function-calling"
```

### Custom LoRA Configuration

```bash
python train_qwen3_function_calling.py \
    --lora_r 128 \
    --lora_alpha 32 \
    --lora_dropout 0.05
```

### Full Fine-tuning (No LoRA)

Requires significantly more GPU memory:
```bash
python train_qwen3_function_calling.py \
    --use_lora false \
    --use_4bit false \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16
```

### Resume from Checkpoint

```bash
python train_qwen3_function_calling.py \
    --model_name_or_path "./checkpoints/qwen3-function-calling/checkpoint-500" \
    --resume_from_checkpoint "./checkpoints/qwen3-function-calling/checkpoint-500"
```

## Troubleshooting

### Out of Memory (OOM) Errors

1. Reduce batch size:
   ```bash
   --per_device_train_batch_size 2 --gradient_accumulation_steps 8
   ```

2. Enable gradient checkpointing (already enabled by default):
   ```bash
   --gradient_checkpointing
   ```

3. Use a smaller model:
   ```bash
   --model_name_or_path "Qwen/Qwen2.5-3B-Instruct"
   ```

### Slow Training

1. Ensure you're using bf16:
   ```bash
   --bf16
   ```

2. Install flash-attention:
   ```bash
   pip install flash-attn --no-build-isolation
   ```

3. Increase batch size if you have memory:
   ```bash
   --per_device_train_batch_size 8
   ```

### Poor Function Calling Performance

1. **Increase training data**: Add more diverse examples
2. **Train longer**: Increase epochs or steps
3. **Adjust LoRA rank**: Try higher rank (128) for complex tasks
4. **Check data quality**: Ensure examples are properly formatted
5. **Tune hyperparameters**: Experiment with learning rate and batch size

### Model Not Loading

1. Check if checkpoint directory exists
2. Verify you're using the correct base model
3. Ensure all dependencies are installed:
   ```bash
   pip install -r requirements.txt
   ```

## Model Performance Tips

1. **Data Quality > Quantity**: 100 high-quality examples beat 1000 poor ones
2. **Diverse Examples**: Cover edge cases and variations
3. **Consistent Format**: Ensure all examples follow the same structure
4. **Validation Set**: Always use a separate validation set
5. **Monitor Metrics**: Watch loss curves to detect overfitting

## Contributing

Feel free to submit issues and enhancement requests!

## License

This project is licensed under the MIT License.

## Citation

If you use this code, please cite:

```bibtex
@software{qwen3_function_calling,
  title = {Qwen3 Function Calling Fine-tuning},
  year = {2026},
  url = {https://github.com/yourusername/am1}
}
```

## Acknowledgments

- **Qwen Team** for the amazing Qwen2.5 models
- **HuggingFace** for transformers and PEFT libraries
- **Tim Dettmers** for bitsandbytes and QLoRA

## Resources

- [Qwen2.5 Model Card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [HuggingFace PEFT Documentation](https://huggingface.co/docs/peft)
- [Function Calling Guide](https://platform.openai.com/docs/guides/function-calling)
