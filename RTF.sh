cd /home/ccds-jmzhang/MP-SENet

source ~/.bashrc
conda activate seagcnet

python test_rtf_mpsenet.py \
  --input_dir /home/ccds-jmzhang/data/RTF_test/VBD_BWE \
  --output_dir /home/ccds-jmzhang/data/RTF_test/VBD_BWE_mpse \
  --checkpoint_file /home/ccds-jmzhang/MP-SENet/best_ckpt/g_best_vb \
  --config_file /home/ccds-jmzhang/MP-SENet/config.json \
  --use_chunking True \
  --overlap_ratio 0.5 \
  --max_segment_length 320000 \
  --batch_size 1