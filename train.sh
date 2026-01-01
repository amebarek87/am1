#!/bin/bash

# Training script for Qwen3 Function Calling Fine-tuning
# This script runs the training with optimized settings

echo "Starting Qwen3 function calling fine-tuning..."

# Check if CUDA is available
if ! command -v nvidia-smi &> /dev/null; then
    echo "Warning: nvidia-smi not found. Make sure CUDA is properly installed."
fi

# Create necessary directories
mkdir -p data
mkdir -p checkpoints
mkdir -p logs

# Generate dataset if it doesn't exist
if [ ! -f "data/train_function_calling.jsonl" ]; then
    echo "Generating sample dataset..."
    python prepare_function_calling_dataset.py
fi

# Set environment variables for optimization
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export TOKENIZERS_PARALLELISM=false

# Run training
python train_qwen3_function_calling.py \
    --model_name_or_path "Qwen/Qwen2.5-7B-Instruct" \
    --train_data_path "data/train_function_calling.jsonl" \
    --val_data_path "data/val_function_calling.jsonl" \
    --output_dir "./checkpoints/qwen3-function-calling" \
    --num_train_epochs 3 \
    --per_device_train_batch_size 4 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 2e-4 \
    --weight_decay 0.01 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 10 \
    --save_steps 100 \
    --eval_steps 100 \
    --evaluation_strategy "steps" \
    --save_total_limit 3 \
    --bf16 \
    --gradient_checkpointing \
    --optim "paged_adamw_32bit" \
    --report_to "tensorboard" \
    --seed 42 \
    2>&1 | tee logs/training_$(date +%Y%m%d_%H%M%S).log

echo "Training complete!"
echo "Model saved to: ./checkpoints/qwen3-function-calling"
echo "Logs saved to: logs/"
