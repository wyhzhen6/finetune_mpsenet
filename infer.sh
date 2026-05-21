#!/usr/bin/env bash
#SBATCH -J mpse_infer
#SBATCH -o gpu-job-%j.output
#SBATCH -e gpu-job-%j.error
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH --time=48:00:00


# 设置环境
source ~/.bashrc
conda activate mpsenet

# Configure parameters


cd /home3/yihao/Research/Code/MP-SENet

# 配置参数
INPUT_DIR='/home3/yihao/Research/basebend/sim_final2/val/noisy'
OUTPUT_DIR='/home3/yihao/Research/basebend/sim_final2/val/se'
CHECKPOINT_FILE='/home3/yihao/Research/Code/MP-SENet/best_ckpt/g_00910000'
CONFIG_FILE='/home3/yihao/Research/Code/MP-SENet/best_ckpt/config.json'

# 处理模式配置
USE_CHUNKING='True'
OVERLAP_RATIO=0.5

MAX_SEGMENT_LENGTH=160000
BATCH_SIZE=1

# 运行推理脚本
python /home3/yihao/Research/Code/MP-SENet/inference.py \
    --input_dir "$INPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --checkpoint_file "$CHECKPOINT_FILE" \
    --config_file "$CONFIG_FILE" \
    --use_chunking "$USE_CHUNKING" \
    --overlap_ratio $OVERLAP_RATIO \
    --max_segment_length $MAX_SEGMENT_LENGTH \
    --batch_size $BATCH_SIZE
