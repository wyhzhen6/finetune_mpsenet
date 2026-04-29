from __future__ import absolute_import, division, print_function, unicode_literals
import sys
import glob
import os
import argparse
import json
from re import S
import torch
import librosa
from env import AttrDict
from dataset import mag_pha_stft, mag_pha_istft
from models.model import MPNet
import soundfile as sf
from tqdm import tqdm
import numpy as np

h = None
device = None

def load_checkpoint(filepath, device):
    assert os.path.isfile(filepath)
    print("Loading '{}'".format(filepath))
    checkpoint_dict = torch.load(filepath, map_location=device)
    print("Complete.")
    return checkpoint_dict

def split_audio(audio, segment_length, overlap_ratio=0.5):
    """
    将音频分割成小段（支持重叠）
    Args:
        audio: 音频数组
        segment_length: 每段长度（样本数）
        overlap_ratio: 重叠比例（0.0-0.5），例如0.25表示25%重叠
    Returns:
        segments: 音频段列表
        segment_info: 每段的信息 [(start, actual_length, overlap_start, overlap_end), ...]
    """
    segments = []
    segment_info = []

    # 计算重叠长度和步长
    overlap_length = int(segment_length * overlap_ratio)
    step_size = segment_length - overlap_length

    start = 0
    while start < len(audio):
        end = min(start + segment_length, len(audio))
        segment = audio[start:end]
        actual_length = len(segment)

        # 计算当前段的重叠区域
        overlap_start = overlap_length if start > 0 else 0
        overlap_end = overlap_length if end < len(audio) else 0

        # 如果段太短，用零填充到固定长度
        if len(segment) < segment_length:
            segment = np.pad(segment, (0, segment_length - len(segment)))

        segments.append(segment)
        segment_info.append((start, actual_length, overlap_start, overlap_end))

        # 如果已经到达音频末尾，退出循环
        if end >= len(audio):
            break

        start += step_size

    return segments, segment_info

def merge_audio_segments(segments, segment_info, original_length):
    """
    合并音频段（重叠区域简单取平均）
    Args:
        segments: 处理后的音频段
        segment_info: 每段的信息 [(start, actual_length, overlap_start, overlap_end), ...]
        original_length: 原始音频长度
    Returns:
        merged_audio: 合并后的音频
    """
    merged = np.zeros(original_length)
    count = np.zeros(original_length)  # 记录每个位置被覆盖的次数

    for segment, (start, actual_length, overlap_start, overlap_end) in zip(segments, segment_info):
        end = start + actual_length
        segment_data = segment[:actual_length]

        # 直接累加音频数据
        merged[start:end] += segment_data
        count[start:end] += 1

    # 重叠区域取平均（避免除零）
    count[count == 0] = 1
    merged = merged / count

    return merged

def process_segments_batch(model, segments, batch_size=1):
    """
    批量处理音频段（使用chunk归一化）
    Args:
        model: 模型
        segments: 音频段列表
        batch_size: 批处理大小
    Returns:
        enhanced_segments: 增强后的音频段列表
    """
    enhanced_segments = []

    for i in range(0, len(segments), batch_size):
        batch_segments = segments[i:i+batch_size]
        batch_tensors = []
        batch_norm_factors = []

        # 准备批次数据（每个段单独计算归一化因子）
        for segment in batch_segments:
                segment_tensor = torch.FloatTensor(segment).to(device)
                norm_factor = torch.sqrt(len(segment_tensor) / torch.sum(segment_tensor ** 2.0)).to(device)
                segment_tensor = segment_tensor * norm_factor  # 不再 unsqueeze(0)
                batch_tensors.append(segment_tensor)
                batch_norm_factors.append(norm_factor)

        # 效率高的实现 - 直接使用stack
        batch_tensor = torch.stack(batch_tensors).to(device)

        with torch.no_grad():
            torch.cuda.empty_cache()  # 清理内存
            noisy_amp, noisy_pha, noisy_com = mag_pha_stft(batch_tensor, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
            amp_g, pha_g, com_g = model(noisy_amp, noisy_pha)
            audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)

            # 处理批次输出（使用各自的归一化因子）
            for j, norm_factor in enumerate(batch_norm_factors):
                enhanced_segment = (audio_g[j] / norm_factor).cpu().numpy()
                enhanced_segments.append(enhanced_segment)

    return enhanced_segments

def inference_single_file(model, input_file, output_file, max_length=80000, batch_size=1, use_chunking=True, overlap_ratio=0.5):
    """
    处理单个音频文件（支持批量分段处理或整段处理，使用chunk归一化）
    Args:
        model: 模型
        input_file: 输入文件路径
        output_file: 输出文件路径
        max_length: 最大段长度（样本数）
        batch_size: 批处理大小
        use_chunking: 是否使用分段处理，False时直接处理整段音频
        overlap_ratio: 重叠比例（0.0-0.5），仅在use_chunking=True时有效
    """
    try:
        # 加载音频
        noisy_wav, _ = librosa.load(input_file, sr=h.sampling_rate)
        original_length = len(noisy_wav)

        # 如果不使用分段处理，直接处理整段音频
        if not use_chunking:
            noisy_wav_tensor = torch.FloatTensor(noisy_wav).to(device)
            norm_factor = torch.sqrt(len(noisy_wav_tensor) / torch.sum(noisy_wav_tensor ** 2.0)).to(device)
            noisy_wav_tensor = (noisy_wav_tensor * norm_factor).unsqueeze(0)

            with torch.no_grad():
                noisy_amp, noisy_pha, noisy_com = mag_pha_stft(noisy_wav_tensor, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                amp_g, pha_g, com_g = model(noisy_amp, noisy_pha)
                audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                audio_g = audio_g / norm_factor
                enhanced_audio = audio_g.squeeze().cpu().numpy()
        # 如果音频较短或使用分段处理
        elif len(noisy_wav) <= max_length:
            noisy_wav_tensor = torch.FloatTensor(noisy_wav).to(device)
            norm_factor = torch.sqrt(len(noisy_wav_tensor) / torch.sum(noisy_wav_tensor ** 2.0)).to(device)
            noisy_wav_tensor = (noisy_wav_tensor * norm_factor).unsqueeze(0)

            with torch.no_grad():
                noisy_amp, noisy_pha, noisy_com = mag_pha_stft(noisy_wav_tensor, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                amp_g, pha_g, com_g = model(noisy_amp, noisy_pha)
                audio_g = mag_pha_istft(amp_g, pha_g, h.n_fft, h.hop_size, h.win_size, h.compress_factor)
                audio_g = audio_g / norm_factor
                enhanced_audio = audio_g.squeeze().cpu().numpy()
        else:
            # 分段处理（支持批量和重叠，使用chunk归一化）
            segments, segment_info = split_audio(noisy_wav, max_length, overlap_ratio)
            enhanced_segments = process_segments_batch(model, segments, batch_size)

            # 合并段（支持重叠区域平滑处理）
            enhanced_audio = merge_audio_segments(enhanced_segments, segment_info, original_length)

        # 保存结果
        sf.write(output_file, enhanced_audio, h.sampling_rate, 'PCM_16')
        return True

    except Exception as e:
        print(f"Error processing {os.path.basename(input_file)}: {str(e)}")
        return False

def inference(input_dir, output_dir, checkpoint_file, max_length=80000, batch_size=1, use_chunking=True, overlap_ratio=0.5):
    """
    推理函数（支持长音频分段处理和批量处理）
    Args:
        input_dir: 输入噪声音频目录
        output_dir: 输出增强音频目录
        checkpoint_file: 模型checkpoint文件路径
        max_length: 最大段长度（样本数）
        batch_size: 批处理大小（用于分段处理）
        use_chunking: 是否使用分段处理，False时直接处理整段音频
        overlap_ratio: 重叠比例（0.0-0.5），仅在use_chunking=True时有效
    """
    model = MPNet(h).to(device)
    state_dict = load_checkpoint(checkpoint_file, device)
    model.load_state_dict(state_dict['generator'])
    model.eval()

    # 更全面的文件扩展名检查
    audio_extensions = ('.wav', '.WAV', '.flac', '.FLAC', '.mp3', '.MP3', '.m4a', '.M4A')
    
    # 检查目录
    if not os.path.exists(input_dir):
        print(f"Input directory does not exist: {input_dir}")
        return
    
    # 获取所有音频文件（不包括子文件夹）
    all_files = os.listdir(input_dir)
    test_indexes = [f for f in all_files 
                   if os.path.isfile(os.path.join(input_dir, f)) and 
                   f.endswith(audio_extensions)]
    
    print(f"Directory: {input_dir}")
    print(f"Total files in directory: {len(all_files)}")
    print(f"Audio files found: {len(test_indexes)}")
    
    if len(test_indexes) == 0:
        print("No audio files found! Checking file extensions...")
        print("Files in directory:", all_files[:10])  # 显示前10个文件
        return
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Using chunking: {'Yes' if use_chunking else 'No (whole audio)'}")
    if use_chunking:
        print(f"Using segment length: {max_length/h.sampling_rate:.1f}s")
        print(f"Using overlap ratio: {overlap_ratio:.1%}")
        print(f"Using batch size: {batch_size}")
    print(f"Output directory: {output_dir}")

    successful_count = 0
    failed_count = 0

    # 使用tqdm替代rich.progress，并添加更详细的进度信息
    for index in tqdm(test_indexes, desc="Processing audio files", unit="file"):
        input_file = os.path.join(input_dir, index)
        output_file = os.path.join(output_dir, index)
        
        # 更新进度条描述以显示当前文件
        tqdm.write(f"Processing: {index}")
        
        if inference_single_file(model, input_file, output_file, max_length, batch_size, use_chunking, overlap_ratio):
            successful_count += 1
            tqdm.write(f"✓ Successfully processed: {index}")
        else:
            failed_count += 1
            tqdm.write(f"✗ Failed to process: {index}")

    print(f"\nInference completed!")
    print(f"Successfully processed: {successful_count} files")
    print(f"Failed: {failed_count} files")
    print(f"Results saved to: {output_dir}")

    return successful_count, failed_count

def setup_inference(checkpoint_file, config_file):
    """
    设置推理环境
    """
    print('Initializing Inference Process..')
    
    if not os.path.exists(checkpoint_file):
        print(f"Checkpoint file not found: {checkpoint_file}")
        return False
    
    if not os.path.exists(config_file):
        print(f"Config file not found: {config_file}")
        return False
        
    with open(config_file) as f:
        data = f.read()

    global h, device
    json_config = json.loads(data)
    h = AttrDict(json_config)

    torch.manual_seed(h.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(h.seed)
        device = torch.device('cuda')
        print(f"Using CUDA device: {torch.cuda.get_device_name()}")
        print(f"Available GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device('cpu')
        print("Using CPU device")
    
    print("Setup completed successfully!")
    return True

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='MP-SENet Inference')
    parser.add_argument('--input_dir', type=str, required=True, help='输入音频目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出音频目录')
    parser.add_argument('--checkpoint_file', type=str, required=True, help='模型checkpoint文件路径')
    parser.add_argument('--config_file', type=str, required=True, help='配置文件路径')
    parser.add_argument('--use_chunking', type=lambda x: x.lower() == 'true', default=True, 
                        help='是否使用分段处理 (True/False)')
    parser.add_argument('--overlap_ratio', type=float, default=0.5, 
                        help='重叠比例 (0.0-0.5)')
    parser.add_argument('--max_segment_length', type=int, default=320000, 
                        help='最大段长度（样本数）')
    parser.add_argument('--batch_size', type=int, default=8, 
                        help='批处理大小')
    
    args = parser.parse_args()
    
    INPUT_DIR = args.input_dir
    OUTPUT_DIR = args.output_dir
    CHECKPOINT_FILE = args.checkpoint_file
    CONFIG_FILE = args.config_file

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/RATS/test/10samples/noisy'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/RATS/test/10samples/processed/mpse_opens'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/g_best_dns'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/Test_Ali/Test_Ali_far/audio_dir'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/Test_Ali/Test_Ali_far/audio_dir/se_target'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_se_target/g_best'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_se_target/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/test_new_5_30/lower_noisy'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/test_new_5_30/processed/se_target'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_se_target/g_best'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_se_target/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/test_new_5_30/lower_noisy'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/test_new_5_30/processed/agc_target'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/g_best'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/MMCSG/audio/CH1/eval'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/MMCSG/audio/CH1/eval/agc_target'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/g_best'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/CHiME6_eval/CHiME6/audio/CH1/eval'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/CHiME6_eval/CHiME6/audio/CH1/eval/agc_target'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/g_best'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/Test_Ali/Test_Ali_far/audio_dir'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/Test_Ali/Test_Ali_far/audio_dir/agc_target'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/g_best'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/model/origin_agc_target/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/voicebank-demand/noisy_testset_wav'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/voicebank-demand/new_best'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/voicebank-demand/model/new_best/g_00006000'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/voicebank-demand/model/new_best/config.json'


    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/Test_Ali/Test_Ali_far/audio_dir'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/Test_Ali/Test_Ali_far/audio_dir/opensourced_ckpt'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/g_best_vb'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/config.json'

    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/CHiME6_eval/CHiME6/audio/CH1/eval'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/CHiME6_eval/CHiME6/audio/CH1/eval/opensourced_ckpt'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/g_best_vb'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/config.json'


    # INPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/test_new_5_30/lower_noisy'
    # OUTPUT_DIR = '/home/users/ntu/ccdsjmzh/scratch/LibriTTS/test_new_5_30/processed/opensourced_ckpt'
    # CHECKPOINT_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/g_best_vb'
    # CONFIG_FILE = '/home/users/ntu/ccdsjmzh/scratch/MP-SENet/MP-SENet_original/best_ckpt/config.json'


    # 处理模式配置
    USE_CHUNKING = args.use_chunking # 设置为False时直接处理整段音频，不进行分段
    OVERLAP_RATIO = args.overlap_ratio  # 重叠比例（0.0-0.5），仅在USE_CHUNKING=True时有效

    # 根据GPU内存调整段长度和批处理大小（仅在USE_CHUNKING=True时有效）
    MAX_SEGMENT_LENGTH = args.max_segment_length
    BATCH_SIZE = args.batch_size
    # 首先设置推理环境
    print("=== Setting up inference environment ===")
    if not setup_inference(CHECKPOINT_FILE, CONFIG_FILE):
        print("Setup failed. Please check your file paths.")
        return

    # 检查输入目录是否存在
    if not os.path.exists(INPUT_DIR):
        print(f"Input directory does not exist: {INPUT_DIR}")
        return

    # 文件检查
    print("=== File Check ===")
    all_files = os.listdir(INPUT_DIR)
    audio_files = [f for f in all_files
                   if os.path.isfile(os.path.join(INPUT_DIR, f)) and
                   f.endswith(('.wav', '.WAV', '.flac', '.FLAC', '.mp3', '.MP3'))]
    print(f"Total files in input directory: {len(all_files)}")
    print(f"Audio files detected: {len(audio_files)}")
    if len(audio_files) > 0:
        print(f"Sample audio files: {audio_files[:5]}")
    else:
        print(f"No audio files found, exiting...")
        return

    print(f"\n=== Starting Inference ===")
    # 运行推理
    successful, failed = inference(INPUT_DIR, OUTPUT_DIR, CHECKPOINT_FILE, MAX_SEGMENT_LENGTH, BATCH_SIZE, USE_CHUNKING, OVERLAP_RATIO)

    print(f"\n{'='*60}")
    print("Processing completed!")
    print(f"Successfully processed: {successful} files")
    print(f"Failed: {failed} files")
    print(f"Results saved to: {OUTPUT_DIR}")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
