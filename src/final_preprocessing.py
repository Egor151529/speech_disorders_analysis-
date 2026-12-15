"""Итоговая предобработка сохранённых вариантов шумоподавления."""
import shutil
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm
from config import (DATA_DIR, METADATA_DIR, SAMPLE_RATE, TARGET_TRUE_PEAK,
                    TARGET_LUFS, TRUE_PEAK_MARGIN, MIN_LOUDNESS_DURATION,
                    LOUDNESS_NORMALIZATION_ENABLED, LOUDNESS_TOLERANCE)
from src.preprocessing import normalize_loudness, measure_audio_loudness, apply_linear_gain

METHODS = ('baseline', 'spectral_gating', 'spectral_subtraction')
SOURCE = DATA_DIR / 'experiments' / 'noise_reduction'
OUTPUT = DATA_DIR / 'final'
REPORT = METADATA_DIR / 'noise_reduction_comparison.csv'
FINAL_REPORT = METADATA_DIR / 'final_metadata.csv'


def process(row):
    relative = Path(*PureWindowsPath(row['relative_path']).parts)
    if relative.is_absolute() or '..' in relative.parts or len(relative.parts) != 4:
        raise ValueError(f'Invalid relative path: {relative}')
    source = SOURCE / row['method'] / relative
    target = OUTPUT / row['method'] / relative
    x, sr = sf.read(source, dtype='float64')
    if sr != SAMPLE_RATE or x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('Invalid input audio format or samples')
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix('.tmp.wav')
    try:
        if LOUDNESS_NORMALIZATION_ENABLED and len(x)/sr >= MIN_LOUDNESS_DURATION:
            metrics = normalize_loudness(source, temp)
            status = 'applied' if np.isfinite(metrics['input_i']) and np.isfinite(metrics['output_i']) else 'undefined_loudness'
        else:
            before = measure_audio_loudness(source)
            tp = before['true_peak']
            peak = np.max(np.abs(x))
            gain = min(0., TARGET_TRUE_PEAK-TRUE_PEAK_MARGIN-tp if np.isfinite(tp) else 0., 20*np.log10(.999/peak) if peak else 0.)
            sf.write(temp, apply_linear_gain(x, gain), sr, subtype='PCM_16')
            after = measure_audio_loudness(temp)
            metrics = dict(input_i=before['lufs'], input_tp=tp, output_i=after['lufs'], output_tp=after['true_peak'], gain_db=gain, peak_limited=gain<0, max_gain_limited=False)
            status = 'skipped_short' if LOUDNESS_NORMALIZATION_ENABLED else 'disabled'
        y, out_sr = sf.read(temp, dtype='float64')
        info = sf.info(temp)
        if out_sr != sr or y.shape != x.shape or info.subtype != 'PCM_16' or not np.isfinite(y).all():
            raise ValueError('Output format or duration changed')
        tp = metrics['output_tp']
        if np.isfinite(tp) and tp > TARGET_TRUE_PEAK:
            raise ValueError(f'True Peak exceeded: {tp}')
        if np.max(np.abs(y)) >= 32767/32768:
            raise ValueError('Output sample peak at full scale')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return dict(final_path=str(target.relative_to(DATA_DIR.parent)), final_duration=info.duration,
                final_sample_rate=info.samplerate, final_channels=info.channels,
                final_subtype=info.subtype, final_frames=info.frames,
                final_loudness_status=status, final_input_lufs=metrics['input_i'],
                final_lufs=metrics['output_i'], final_input_true_peak=metrics['input_tp'],
                final_true_peak=tp, final_gain_db=metrics['gain_db'],
                final_peak_limited=metrics['peak_limited'], final_max_gain_limited=metrics['max_gain_limited'],
                final_lufs_within_tolerance=abs(metrics['output_i']-TARGET_LUFS)<=LOUDNESS_TOLERANCE if np.isfinite(metrics['output_i']) else np.nan,
                final_true_peak_verified=bool(np.isfinite(tp)), final_error=None)


def main():
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('FFmpeg not found in PATH')
    df = pd.read_csv(REPORT)
    df = df[df.experiment_error.isna() & df.method.isin(METHODS)].copy()
    if df.empty or df.duplicated(['relative_path','method']).any():
        raise ValueError('Empty report or duplicate recording/method pairs')
    if not df.groupby('relative_path').method.nunique().eq(len(METHODS)).all():
        raise ValueError('Incomplete experimental groups')
    records = []
    for row in tqdm(df.to_dict('records'), desc='Final preprocessing'):
        rel = PureWindowsPath(row['relative_path'])
        item = {**row, 'session': rel.parts[1], 'file_id': rel.stem,
                'gender': 'female' if row['speaker_id'].startswith('F') else 'male',
                'diagnosis': 'control' if 'C' in row['speaker_id'] else 'dysarthria'}
        try:
            item.update(process(row))
        except Exception as error:
            item['final_error'] = str(error)
        records.append(item)
    result = pd.DataFrame(records)
    FINAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(FINAL_REPORT, index=False, encoding='utf-8-sig')
    valid = result[result.final_error.isna()]
    print('\n========== FINAL PREPROCESSING ==========')
    print('Total:', len(result), 'Successful:', len(valid), 'Failed:', len(result)-len(valid))
    if not valid.empty:
        print(valid.groupby('method').size())
        print(valid.groupby('method')[['final_lufs','final_true_peak','final_gain_db']].agg(['count','mean','median']))
        print(valid.groupby(['method','final_loudness_status']).size())
        print('Undefined True Peak:', (~valid.final_true_peak_verified).sum())
    print('Report:', FINAL_REPORT)
    if len(valid) != len(result):
        print(result.loc[result.final_error.notna(), 'final_error'].value_counts().head(10))
        raise SystemExit(1)


if __name__ == '__main__':
    main()
