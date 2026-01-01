#!/bin/bash

# Quick Start Script for Qwen3 Function Calling Fine-tuning
# This script sets up everything and runs a minimal training example

set -e  # Exit on error

echo "=========================================="
echo "Qwen3 Function Calling - Quick Start"
echo "=========================================="
echo ""

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"

# Check if CUDA is available
if command -v nvidia-smi &> /dev/null; then
    echo "✓ CUDA detected"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "⚠ Warning: CUDA not detected. Training will be slow on CPU."
fi

echo ""
echo "Step 1: Installing dependencies..."
echo "-----------------------------------"
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✓ Dependencies installed"

echo ""
echo "Step 2: Creating directories..."
echo "--------------------------------"
mkdir -p data
mkdir -p checkpoints
mkdir -p logs
echo "✓ Directories created"

echo ""
echo "Step 3: Generating sample dataset..."
echo "-------------------------------------"
python prepare_function_calling_dataset.py
echo "✓ Dataset generated"

# Check dataset size
train_lines=$(wc -l < data/train_function_calling.jsonl)
val_lines=$(wc -l < data/val_function_calling.jsonl)
echo "  - Training examples: $train_lines"
echo "  - Validation examples: $val_lines"

echo ""
echo "Step 4: Starting training..."
echo "-----------------------------"
echo "This may take a while depending on your hardware."
echo "You can monitor progress with TensorBoard:"
echo "  tensorboard --logdir ./checkpoints/qwen3-function-calling"
echo ""

# Run training with minimal configuration for quick testing
python train_qwen3_function_calling.py \
    --model_name_or_path "Qwen/Qwen2.5-7B-Instruct" \
    --train_data_path "data/train_function_calling.jsonl" \
    --val_data_path "data/val_function_calling.jsonl" \
    --output_dir "./checkpoints/qwen3-function-calling" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --learning_rate 2e-4 \
    --save_steps 50 \
    --eval_steps 50 \
    --logging_steps 5 \
    --bf16 \
    --gradient_checkpointing \
    --report_to "tensorboard" \
    2>&1 | tee logs/quickstart_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "=========================================="
echo "✓ Training complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Test the model:"
echo "   python inference_function_calling.py --model_path ./checkpoints/qwen3-function-calling"
echo ""
echo "2. Interactive mode:"
echo "   python inference_function_calling.py --model_path ./checkpoints/qwen3-function-calling --interactive"
echo ""
echo "3. Run examples:"
echo "   python example_usage.py"
echo ""
echo "4. For full training with more epochs, run:"
echo "   bash train.sh"
echo ""
