import os
import csv
import random
import torch
import torch.utils.data
import librosa

AUDIO_EXTENSIONS = ('.wav', '.flac')
_EMPTY_PATH_VALUES = {'', 'none', 'nan'}


def normalize_path_list(value, name='path', required=False):
    if value is None:
        if required:
            raise ValueError(f"{name} must not be empty")
        return []

    raw_items = value if isinstance(value, (list, tuple)) else [value]
    normalized = []
    for item in raw_items:
        if item is None:
            continue
        text = str(item).replace('\r', '\n').replace(',', '\n')
        for part in text.split('\n'):
            path = part.strip()
            if path.lower() in _EMPTY_PATH_VALUES:
                continue
            normalized.append(os.path.expandvars(os.path.expanduser(path)))

    if required and not normalized:
        raise ValueError(f"{name} must not be empty")
    return normalized


def _format_paths(paths, limit=5):
    shown = ', '.join(paths[:limit])
    if len(paths) > limit:
        shown += f", ... (+{len(paths) - limit} more)"
    return shown


def _validate_existing_dirs(paths, name):
    missing = [path for path in paths if not os.path.isdir(path)]
    if missing:
        raise FileNotFoundError(f"{name} contains missing directories: {_format_paths(missing)}")


def normalize_paired_dirs(clean_value, noisy_value, clean_name, noisy_name, required=True, must_exist=True):
    clean_dirs = normalize_path_list(clean_value, name=clean_name, required=required)
    noisy_dirs = normalize_path_list(noisy_value, name=noisy_name, required=required)
    if len(clean_dirs) != len(noisy_dirs):
        raise ValueError(
            f"{clean_name} count ({len(clean_dirs)}) must match "
            f"{noisy_name} count ({len(noisy_dirs)}). "
            "For multi-dataset training, pass paired clean/noisy dirs in the same order."
        )
    if must_exist:
        _validate_existing_dirs(clean_dirs, clean_name)
        _validate_existing_dirs(noisy_dirs, noisy_name)
    return clean_dirs, noisy_dirs


def is_audio_file(filename):
    return os.path.splitext(filename)[1].lower() in AUDIO_EXTENSIONS


def _list_audio_filenames(audio_dir):
    return [
        filename for filename in os.listdir(audio_dir)
        if is_audio_file(filename) and os.path.isfile(os.path.join(audio_dir, filename))
    ]


def _resolve_index_path(audio_dir, filename):
    if os.path.splitext(filename)[1]:
        return os.path.join(audio_dir, filename)
    return os.path.join(audio_dir, filename + '.wav')


def mag_pha_stft(y, n_fft, hop_size, win_size, compress_factor=1.0, center=True):

    hann_window = torch.hann_window(win_size).to(y.device)
    stft_spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window,
                           center=center, pad_mode='reflect', normalized=False, return_complex=True)
    stft_spec = torch.view_as_real(stft_spec)
    mag = torch.sqrt(stft_spec.pow(2).sum(-1)+(1e-9))
    pha = torch.atan2(stft_spec[:, :, :, 1]+(1e-10), stft_spec[:, :, :, 0]+(1e-5))
    # Magnitude Compression
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag*torch.cos(pha), mag*torch.sin(pha)), dim=-1)

    return mag, pha, com


def mag_pha_istft(mag, pha, n_fft, hop_size, win_size, compress_factor=1.0, center=True):
    # Magnitude Decompression
    mag = torch.pow(mag, (1.0/compress_factor))
    com = torch.complex(mag*torch.cos(pha), mag*torch.sin(pha))
    hann_window = torch.hann_window(win_size).to(com.device)
    wav = torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window, center=center)

    return wav


def _normalize_csv_value(v):
    if v is None:
        return None
    v = str(v).strip()
    if v.lower() in _EMPTY_PATH_VALUES:
        return None
    return os.path.expandvars(os.path.expanduser(v))


def _read_clean_noisy_pairs_from_single_csv(csv_path):
    def _norm(v):
        return _normalize_csv_value(v)

    noisy_candidates = {
        'noisy', 'noisy_path', 'mix', 'mix_path', 'mixture', 'mixture_path',
        'input', 'input_path'
    }
    clean_candidates = {
        'clean', 'clean_path', 'target', 'target_path', 'ref', 'ref_path'
    }

    pairs = []
    with open(csv_path, 'r', newline='') as f:
        sample = f.read(4096)
        f.seek(0)
        has_header = False
        try:
            has_header = csv.Sniffer().has_header(sample)
        except Exception:
            has_header = False

        if has_header:
            reader = csv.DictReader(f)
            fieldnames = [str(x).strip() for x in (reader.fieldnames or [])]
            field_map = {name.lower(): name for name in fieldnames}
            noisy_col = None
            clean_col = None
            for k in noisy_candidates:
                if k in field_map:
                    noisy_col = field_map[k]
                    break
            for k in clean_candidates:
                if k in field_map:
                    clean_col = field_map[k]
                    break
            if noisy_col is None or clean_col is None:
                raise ValueError(
                    f"CSV header must contain noisy and clean columns. Got columns: {fieldnames}"
                )
            for row in reader:
                noisy_path = _norm(row.get(noisy_col))
                clean_path = _norm(row.get(clean_col))
                if noisy_path is None or clean_path is None:
                    continue
                pairs.append((clean_path, noisy_path))
        else:
            reader = csv.reader(f)
            for row in reader:
                if row is None or len(row) < 2:
                    continue
                noisy_path = _norm(row[0])
                clean_path = _norm(row[1])
                if noisy_path is None or clean_path is None:
                    continue
                pairs.append((clean_path, noisy_path))
    return pairs


def _read_clean_noisy_pairs_from_csv(csv_path):
    csv_paths = normalize_path_list(csv_path, name='csv')
    pairs = []
    for path in csv_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CSV file not found: {path}")
        pairs.extend(_read_clean_noisy_pairs_from_single_csv(path))
    return pairs


def _shuffle_take(indexes, max_count, seed=1234):
    indexes = list(indexes)
    num_to_use = min(max_count, len(indexes))
    random.Random(seed).shuffle(indexes)
    return indexes[:num_to_use]


def _split_validation_from_train(training_indexes, max_count, seed=1234):
    training_indexes = list(training_indexes)
    validation_indexes = _shuffle_take(training_indexes, max_count, seed=seed)
    validation_set = set(validation_indexes)
    training_indexes = [item for item in training_indexes if item not in validation_set]
    return training_indexes, validation_indexes


def _dir_indexes_to_path_pairs(indexes, clean_dirs, noisy_dirs):
    path_pairs = []
    for dir_idx, filename in indexes:
        path_pairs.append((
            _resolve_index_path(clean_dirs[dir_idx], filename),
            _resolve_index_path(noisy_dirs[dir_idx], filename),
        ))
    return path_pairs


def get_dataset_filelist(a):
    train_csv = getattr(a, 'train_csv', None)
    test_csv = getattr(a, 'test_csv', None)
    validation_source = getattr(a, 'validation_source', 'test')
    validation_from_train_count = max(0, int(getattr(a, 'validation_from_train_count', 200)))
    validation_sample_seed = int(getattr(a, 'validation_sample_seed', 1234))
    train_csv_paths = normalize_path_list(train_csv, name='train_csv')
    test_csv_paths = normalize_path_list(test_csv, name='test_csv')
    if train_csv_paths or test_csv_paths:
        training_indexes = _read_clean_noisy_pairs_from_csv(train_csv)
        if len(training_indexes) == 0:
            raise ValueError("No training pairs found in train_csv")
        if validation_source == 'train':
            training_indexes, validation_indexes = _split_validation_from_train(
                training_indexes, validation_from_train_count, seed=validation_sample_seed
            )
        else:
            validation_indexes = _read_clean_noisy_pairs_from_csv(test_csv)
            validation_indexes = _shuffle_take(validation_indexes, 900, seed=validation_sample_seed)
        test_indexes = validation_indexes.copy()
        return training_indexes, validation_indexes, test_indexes

    train_clean_dirs, train_noisy_dirs = normalize_paired_dirs(
        a.input_train_clean_dir,
        a.input_train_noisy_dir,
        'input_train_clean_dir',
        'input_train_noisy_dir',
    )
    
    # Get all training files - use the full training set
    train_clean_files = []
    train_noisy_files = []
    for idx, (clean_dir, noisy_dir) in enumerate(zip(train_clean_dirs, train_noisy_dirs)):
        clean_files = [(idx, f) for f in _list_audio_filenames(clean_dir)]
        noisy_files = [(idx, f) for f in _list_audio_filenames(noisy_dir)]
        train_clean_files.extend(clean_files)
        train_noisy_files.extend(noisy_files)
    
    training_indexes = list(set(train_clean_files) & set(train_noisy_files))
    training_indexes.sort()
    if len(training_indexes) == 0:
        raise ValueError("No paired training audio files found in the provided clean/noisy directories")

    if validation_source == 'train':
        training_indexes, sampled_validation_indexes = _split_validation_from_train(
            training_indexes, validation_from_train_count, seed=validation_sample_seed
        )
        validation_indexes = _dir_indexes_to_path_pairs(sampled_validation_indexes, train_clean_dirs, train_noisy_dirs)
        test_indexes = validation_indexes.copy()
        return training_indexes, validation_indexes, test_indexes

    # Use test files as validation set.
    test_clean_dirs, test_noisy_dirs = normalize_paired_dirs(
        a.input_test_clean_dir,
        a.input_test_noisy_dir,
        'input_test_clean_dir',
        'input_test_noisy_dir',
    )
    test_clean_files = []
    test_noisy_files = []
    for idx, (clean_dir, noisy_dir) in enumerate(zip(test_clean_dirs, test_noisy_dirs)):
        clean_files = [(idx, f) for f in _list_audio_filenames(clean_dir)]
        noisy_files = [(idx, f) for f in _list_audio_filenames(noisy_dir)]
        test_clean_files.extend(clean_files)
        test_noisy_files.extend(noisy_files)
    
    validation_indexes = list(set(test_clean_files) & set(test_noisy_files))
    validation_indexes.sort()
    
    # Randomly select 900 validation files across all validation directories.
    sampled_validation_indexes = _shuffle_take(validation_indexes, 900, seed=validation_sample_seed)
    validation_indexes = _dir_indexes_to_path_pairs(sampled_validation_indexes, test_clean_dirs, test_noisy_dirs)
    
    # test_indexes can be the same as validation_indexes or empty if not needed
    test_indexes = validation_indexes.copy()

    return training_indexes, validation_indexes, test_indexes


class Dataset(torch.utils.data.Dataset):
    def __init__(self, training_indexes, clean_wavs_dir, noisy_wavs_dir, segment_size, 
                sampling_rate, split=True, shuffle=True, n_cache_reuse=1, device=None,
                target_self_normalize=False):
        self.audio_indexes = training_indexes
        random.seed(1234)
        if shuffle:
            random.shuffle(self.audio_indexes)
        self.clean_wavs_dirs = normalize_path_list(clean_wavs_dir, name='clean_wavs_dir')
        self.noisy_wavs_dirs = normalize_path_list(noisy_wavs_dir, name='noisy_wavs_dir')
        self.segment_size = segment_size
        self.sampling_rate = sampling_rate
        self.split = split
        self.cached_clean_wav = None
        self.cached_noisy_wav = None
        self.n_cache_reuse = n_cache_reuse
        self._cache_ref_count = 0
        self.device = device
        self.target_self_normalize = bool(target_self_normalize)

    def __getitem__(self, index):
        item = self.audio_indexes[index]
        if self._cache_ref_count == 0:
            if isinstance(item, (tuple, list)) and len(item) == 2 and isinstance(item[0], int):
                dir_idx, filename = item
                clean_path = _resolve_index_path(self.clean_wavs_dirs[dir_idx], filename)
                noisy_path = _resolve_index_path(self.noisy_wavs_dirs[dir_idx], filename)
            else:
                clean_path, noisy_path = item
            clean_audio, _ = librosa.load(clean_path, sr=self.sampling_rate)
            noisy_audio, _ = librosa.load(noisy_path, sr=self.sampling_rate)
            length = min(len(clean_audio), len(noisy_audio))
            clean_audio, noisy_audio = clean_audio[: length], noisy_audio[: length]
            self.cached_clean_wav = clean_audio
            self.cached_noisy_wav = noisy_audio
            self._cache_ref_count = self.n_cache_reuse
        else:
            clean_audio = self.cached_clean_wav
            noisy_audio = self.cached_noisy_wav
            self._cache_ref_count -= 1
        
        clean_audio, noisy_audio = torch.FloatTensor(clean_audio), torch.FloatTensor(noisy_audio)
        noisy_norm_denom = torch.clamp(torch.sum(noisy_audio ** 2.0), min=1e-12)
        noisy_norm_factor = torch.sqrt(len(noisy_audio) / noisy_norm_denom)
        if self.target_self_normalize:
            clean_norm_denom = torch.clamp(torch.sum(clean_audio ** 2.0), min=1e-12)
            clean_norm_factor = torch.sqrt(len(clean_audio) / clean_norm_denom)
        else:
            clean_norm_factor = noisy_norm_factor
        clean_audio = (clean_audio * clean_norm_factor).unsqueeze(0)
        noisy_audio = (noisy_audio * noisy_norm_factor).unsqueeze(0)

        assert clean_audio.size(1) == noisy_audio.size(1)

        if self.split:
            if clean_audio.size(1) >= self.segment_size:
                max_audio_start = clean_audio.size(1) - self.segment_size
                audio_start = random.randint(0, max_audio_start)
                clean_audio = clean_audio[:, audio_start: audio_start+self.segment_size]
                noisy_audio = noisy_audio[:, audio_start: audio_start+self.segment_size]
            else:
                clean_audio = torch.nn.functional.pad(clean_audio, (0, self.segment_size - clean_audio.size(1)), 'constant')
                noisy_audio = torch.nn.functional.pad(noisy_audio, (0, self.segment_size - noisy_audio.size(1)), 'constant')

        return (clean_audio.squeeze(), noisy_audio.squeeze())

    def __len__(self):
        return len(self.audio_indexes)
