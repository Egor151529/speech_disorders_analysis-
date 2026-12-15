from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import soundfile as sf
import parselmouth
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['baseline', 'spectral_gating', 'spectral_subtraction']
TARGET = -23.0
TOLERANCE = 1.0
PEAK_LIMIT = -1.0

def pitch(path):
    y, sr = sf.read(path)
    f = parselmouth.Sound(y, sampling_frequency=sr).to_pitch().selected_array['frequency']
    voiced = f[f > 0]
    return np.array([voiced.mean() if len(voiced) else np.nan,
                     voiced.std() if len(voiced) else np.nan,
                     np.mean(f > 0) if len(f) else np.nan])

def main():
    meta = ROOT / 'data/metadata'
    plots = ROOT / 'results/plots/final_preprocessing'
    plots.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(meta / 'final_metadata.csv')
    df['loudness_error'] = (df.final_lufs - TARGET).abs()
    df['within_target'] = df.loudness_error <= TOLERANCE
    df['peak_violation'] = df.final_true_peak > PEAK_LIMIT
    df['duration_changed'] = (df.final_duration - df.duration).abs() > 1e-8
    df['format_ok'] = (df.final_sample_rate == 16000) & (df.final_channels == 1) & (df.final_subtype == 'PCM_16')
    summary = df.groupby('method').agg(total=('method','size'), measured=('final_lufs','count'), within_target=('within_target','sum'), mean_lufs=('final_lufs','mean'), mean_error=('loudness_error','mean'), max_true_peak=('final_true_peak','max'), peak_violations=('peak_violation','sum'), duration_changes=('duration_changed','sum'), format_ok=('format_ok','sum'), errors=('final_error','count'))
    summary['compliance_percent'] = 100 * summary.within_target / summary.measured
    summary.to_csv(meta / 'final_preprocessing_summary.csv')
    print(summary.to_string())
    pairs = df.groupby(['relative_path','method']).size().unstack(fill_value=0).reindex(columns=METHODS,fill_value=0)
    print('Incomplete or duplicate triplets:', int((pairs != 1).any(axis=1).sum()))
    print('Undefined True Peak:', df.final_true_peak.isna().sum())
    def boxplot(cols, labels, filename, ylabel, lines=()):
        fig, ax = plt.subplots(figsize=(11,6))
        values = [df.loc[df.method.eq(m), c].dropna() for m in METHODS for c in cols]
        ax.boxplot(values, tick_labels=[f'{m}\n{l}' for m in METHODS for l in labels])
        for v in lines: ax.axhline(v, linestyle='--', color='gray')
        ax.set_ylabel(ylabel); ax.grid(axis='y', alpha=.25)
        fig.tight_layout(); fig.savefig(plots / filename, dpi=160); plt.close(fig)
    boxplot(['final_input_lufs','final_lufs'],['Before','After'],'loudness_before_after.png','LUFS',[-23])
    boxplot(['loudness_error'],[''],'loudness_deviation.png','Absolute error, LU',[1])
    boxplot(['final_true_peak'],[''],'true_peak_distribution.png','dBTP',[-1])
    boxplot(['final_gain_db'],[''],'gain_distribution.png','Gain, dB')
    ax = pd.crosstab(df.method,df.final_loudness_status).plot.bar(stacked=True,figsize=(10,5))
    ax.set_ylabel('Files'); ax.figure.tight_layout(); ax.figure.savefig(plots/'normalization_status.png',dpi=160); plt.close(ax.figure)
    rows = []
    for r in tqdm(df.itertuples(index=False),total=len(df),desc='Acoustic verification'):
        item = {'relative_path':r.relative_path,'method':r.method,'speaker_id':r.speaker_id,'error':''}
        try:
            before = Path(r.output_path)
            if not before.exists():
                before = ROOT/'data/experiments/noise_reduction'/r.method/Path(str(r.relative_path).replace('\\','/'))
            after = ROOT/Path(str(r.final_path).replace('\\','/'))
            a,b = pitch(before),pitch(after)
            for i,k in enumerate(['f0_mean','f0_std','voiced_ratio']):
                item[k+'_before'],item[k+'_after'],item[k+'_delta'] = a[i],b[i],b[i]-a[i]
        except Exception as exc:
            item['error'] = str(exc)
        rows.append(item)
    acoustic = pd.DataFrame(rows)
    acoustic.to_csv(meta/'final_acoustic_comparison.csv',index=False)
    print('Acoustic verification errors:', acoustic.error.ne('').sum())
    fig, axes = plt.subplots(1,3,figsize=(15,5))
    for ax,k in zip(axes,['f0_mean','f0_std','voiced_ratio']):
        col=k+'_delta'
        if col in acoustic:
            ax.boxplot([acoustic.loc[acoustic.method.eq(m),col].dropna() for m in METHODS],tick_labels=['Baseline','Gating','Subtraction'])
        ax.set_title(k+' change'); ax.axhline(0,color='gray',linestyle='--')
    fig.tight_layout(); fig.savefig(plots/'acoustic_feature_changes.png',dpi=160); plt.close(fig)
    print('Reports:',meta); print('Plots:',plots)

if __name__ == '__main__':
    main()
