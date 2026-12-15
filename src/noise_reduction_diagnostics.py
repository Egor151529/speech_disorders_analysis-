"""Paired diagnostics of saved noise reduction variants; no audio modification."""
from pathlib import Path, PureWindowsPath
import numpy as np
import pandas as pd
import soundfile as sf
import parselmouth
from parselmouth.praat import call
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'data/metadata/noise_reduction_comparison.csv'
OUT = ROOT / 'data/metadata/noise_reduction_diagnostics'
PLOTS = ROOT / 'results/plots/noise_reduction_diagnostics'
METHODS = ['baseline', 'spectral_gating', 'spectral_subtraction']
FLOOR, CEILING, STEP = 75, 600, 0.01
FORMANT_CEILING = 5500  # exploratory setting for this female-speaker subset
MAX_EXAMPLES = 12
METRICS = ['f0_mean', 'f0_std', 'voiced_ratio', 'f1', 'f2', 'f3', 'jitter_percent', 'shimmer_percent', 'hnr_db']


def audio_path(row):
    relative = Path(*PureWindowsPath(str(row.relative_path)).parts)
    path = ROOT / 'data/experiments/noise_reduction' / row.method / relative
    return path if path.is_file() else Path(row.output_path)


def load(row):
    x, sr = sf.read(audio_path(row), dtype='float64')
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty mono audio')
    return x, sr


def pitch_track(sound):
    p = sound.to_pitch(time_step=STEP, pitch_floor=FLOOR, pitch_ceiling=CEILING)
    f = p.selected_array['frequency'].copy()
    f[f <= 0] = np.nan
    return p.xs(), f


def features(x, sr):
    result = dict.fromkeys(METRICS, np.nan)
    errors = []
    if len(x) / sr < 0.1:
        return result, 'short recording'
    s = parselmouth.Sound(x, sampling_frequency=sr)
    t, f = np.array([]), np.array([])
    try:
        t, f = pitch_track(s)
        v = np.isfinite(f)
        result['voiced_ratio'] = v.mean() if len(v) else np.nan
        if v.any():
            result.update(f0_mean=np.mean(f[v]), f0_std=np.std(f[v]))
    except Exception as e:
        errors.append(f'pitch: {e}')
    try:
        if np.isfinite(f).any():
            form = s.to_formant_burg(time_step=STEP, max_number_of_formants=5, maximum_formant=min(FORMANT_CEILING, sr/2-100), window_length=0.025, pre_emphasis_from=50)
            for k in range(1, 4):
                values = np.array([form.get_value_at_time(k, float(a)) for a in t[np.isfinite(f)]])
                values = values[np.isfinite(values)]
                result[f'f{k}'] = np.median(values) if len(values) else np.nan
    except Exception as e:
        errors.append(f'formants: {e}')
    if np.isfinite(f).any():
        try:
            pp = call(s, 'To PointProcess (periodic, cc)', FLOOR, CEILING)
            result['jitter_percent'] = 100 * call(pp, 'Get jitter (local)', 0, 0, 1/CEILING, 1/FLOOR, 1.3)
            result['shimmer_percent'] = 100 * call([s, pp], 'Get shimmer (local)', 0, 0, 1/CEILING, 1/FLOOR, 1.3, 1.6)
        except Exception as e:
            errors.append(f'perturbation: {e}')
        try:
            h = s.to_harmonicity_cc(time_step=STEP, minimum_pitch=FLOOR, silence_threshold=0.1, periods_per_window=1.0)
            values = h.values.ravel()
            values = values[np.isfinite(values) & (values > -200)]
            result['hnr_db'] = values.mean() if len(values) else np.nan
        except Exception as e:
            errors.append(f'HNR: {e}')
    return result, '; '.join(errors)


def plot_example(group, number):
    signals = [(r.method, *load(r)) for r in group.itertuples()]
    fig, axes = plt.subplots(len(signals), 1, figsize=(12, 3*len(signals)), squeeze=False, sharex=True)
    for ax, (method, x, sr) in zip(axes[:, 0], signals):
        ax.specgram(x, NFFT=512, Fs=sr, noverlap=384, cmap='magma', vmin=-100, vmax=-30)
        ax.set_ylim(0, min(6000, sr/2))
        ax.set_ylabel('Frequency, Hz')
        ax.set_title(method)
        twin = ax.twinx()
        if len(x)/sr >= .1:
            t, f = pitch_track(parselmouth.Sound(x, sampling_frequency=sr))
            twin.plot(t, f, '.', color='cyan', markersize=2)
        twin.set_ylim(0, CEILING)
        twin.set_ylabel('F0, Hz')
    axes[-1, 0].set_xlabel('Time, s')
    fig.suptitle(str(group.relative_path.iloc[0]))
    fig.tight_layout()
    fig.savefig(PLOTS / f'example_{number:02d}.png', dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(REPORT)
    df = df[df.experiment_error.isna() & df.method.isin(METHODS)].copy()
    if df.duplicated(['relative_path', 'method']).any():
        raise ValueError('Duplicate recording/method pairs')
    base = df[df.method.eq('baseline')].set_index('relative_path')
    if not df.relative_path.isin(base.index).all():
        raise ValueError('Missing baseline')
    baseline_f0 = df.relative_path.map(base.f0_mean)
    df['f0_appeared'] = baseline_f0.isna() & df.f0_mean.notna()
    df['f0_disappeared'] = baseline_f0.notna() & df.f0_mean.isna()
    flags = {'flag_f0': df.f0_mean_change_hz.abs() > 10, 'flag_f0_std': df.f0_std_change_hz.abs() > 10, 'flag_voiced': df.voiced_ratio_change.abs() > .05, 'flag_active': df.speech_attenuation_db > 1, 'flag_snr': df.estimated_snr_db < 0}
    for k, v in flags.items():
        df[k] = v
    cols = list(flags) + ['f0_appeared', 'f0_disappeared']
    df['anomaly_count'] = df[cols].sum(axis=1)
    df['has_anomaly'] = df.anomaly_count > 0
    df['session'] = df.relative_path.map(lambda p: PureWindowsPath(p).parts[1])
    df[df.has_anomaly].to_csv(OUT/'anomalies.csv', index=False, encoding='utf-8-sig')
    for keys, name in [(['method'], 'anomaly_summary'), (['speaker_id', 'method'], 'speaker_summary')]:
        summary = df.groupby(keys)[cols + ['has_anomaly']].sum()
        summary['total'] = df.groupby(keys).size()
        summary['anomaly_percent'] = 100*summary.has_anomaly/summary.total
        summary.to_csv(OUT/f'{name}.csv', encoding='utf-8-sig')
        print(summary.to_string())
    rows = []
    for r in tqdm(df.itertuples(), total=len(df), desc='Acoustic diagnostics'):
        item = {'relative_path': r.relative_path, 'method': r.method}
        try:
            x, sr = load(r)
            values, error = features(x, sr)
            item.update({f'ac_{k}': v for k,v in values.items()})
            item['diagnostic_error'] = error
        except Exception as e:
            item.update({f'ac_{k}': np.nan for k in METRICS})
            item['diagnostic_error'] = str(e)
        rows.append(item)
    df = df.merge(pd.DataFrame(rows), on=['relative_path','method'], validate='one_to_one')
    base = df[df.method.eq('baseline')].set_index('relative_path')
    for k in METRICS:
        col = f'ac_{k}'
        df[f'delta_{k}'] = df[col] - df.relative_path.map(base[col])
        df[f'abs_delta_{k}'] = df[f'delta_{k}'].abs()
    df.to_csv(OUT/'acoustic_comparison.csv', index=False, encoding='utf-8-sig')
    cols = [f'abs_delta_{k}' for k in METRICS]
    df.groupby('method')[cols].agg(['count','mean','median','std']).to_csv(OUT/'acoustic_summary.csv', encoding='utf-8-sig')
    df.groupby(['speaker_id','method'])[cols].agg(['count','mean','median']).to_csv(OUT/'acoustic_by_speaker.csv', encoding='utf-8-sig')
    for k in METRICS:
        col = f'delta_{k}'
        values = [df.loc[df.method.eq(m), col].dropna().to_numpy() for m in METHODS]
        if not any(len(v) for v in values):
            continue
        fig, ax = plt.subplots(figsize=(9,5))
        ax.boxplot(values)
        ax.set_xticks(range(1,4), METHODS)
        ax.set_ylabel(col)
        ax.grid(axis='y', alpha=.3)
        fig.tight_layout()
        fig.savefig(PLOTS/f'{col}.png', dpi=150)
        plt.close(fig)
    candidates = df[df.has_anomaly & df.method.ne('baseline')].copy()
    candidates['severity'] = candidates.anomaly_count + candidates.f0_mean_change_hz.abs().fillna(0)/10 + candidates.voiced_ratio_change.abs().fillna(0)/.05
    chosen = candidates.sort_values('severity', ascending=False).drop_duplicates('relative_path').head(MAX_EXAMPLES)
    chosen.to_csv(OUT/'plot_examples.csv', index=False, encoding='utf-8-sig')
    for i, path in enumerate(chosen.relative_path, 1):
        try:
            plot_example(df[df.relative_path.eq(path)], i)
        except Exception as e:
            print(f'Plot error {path}: {e}')
    print('Rows with diagnostic messages:', df.diagnostic_error.fillna('').ne('').sum())
    print('Reports:', OUT, '\nPlots:', PLOTS)


if __name__ == '__main__':
    main()
