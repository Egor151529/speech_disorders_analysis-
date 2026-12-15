"""Compare frame-level speech activity and pitch on final TORGO recordings."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import soundfile as sf
import parselmouth
import webrtcvad
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data' / 'metadata'
SR = 16000
FRAME = 480
MIN_PAUSE = 0.15


def runs(mask, edges):
    cuts = np.r_[0, np.flatnonzero(mask[1:] != mask[:-1]) + 1, len(mask)]
    return [(bool(mask[a]), float(edges[a]), float(edges[b]))
            for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def metrics(mask, voiced, edges):
    weights = np.diff(edges)
    duration = edges[-1]
    speech = float(weights[mask].sum())
    v = float(weights[mask & voiced].sum())
    active = np.flatnonzero(mask)
    pauses = [b-a for flag, a, b in runs(mask, edges)[1:-1]
              if not flag and b-a >= MIN_PAUSE - 1e-9]
    return dict(duration=duration, speech_duration=speech, speech_ratio=speech/duration,
                pause_count=len(pauses), pause_duration_total=sum(pauses),
                pause_duration_mean=np.mean(pauses) if pauses else 0.,
                pause_duration_std=np.std(pauses) if pauses else 0.,
                pause_duration_max=max(pauses, default=0.),
                leading_silence=edges[active[0]] if active.size else np.nan,
                trailing_silence=duration-edges[active[-1]+1] if active.size else np.nan,
                voiced_duration=v, voiced_ratio=v/duration,
                unvoiced_speech_ratio=(speech-v)/speech if speech else np.nan,
                no_speech=not active.size)


def analyze(path):
    x, sr = sf.read(path, dtype='int16')
    if sr != SR or x.ndim != 1 or not len(x):
        raise ValueError('Expected nonempty mono 16 kHz audio')
    n = len(x)
    starts = np.arange(0, n, FRAME)
    ends = np.minimum(starts+FRAME, n)
    edges = np.r_[starts, n]/SR
    levels = np.array([20*np.log10(max(np.sqrt(np.mean((x[a:b].astype(float)/32768)**2)), 1e-12)) for a,b in zip(starts,ends)])
    # Adaptive threshold: 10 dB above low-energy percentile, capped at peak minus 25 dB.
    threshold = max(-65., min(np.percentile(levels, 20)+10., levels.max()-25.))
    energy = levels >= threshold
    vad = webrtcvad.Vad(1)
    web = np.array([vad.is_speech(np.pad(x[a:b], (0, FRAME-(b-a))).astype('<i2').tobytes(), SR) for a,b in zip(starts,ends)], dtype=bool)
    pitch = parselmouth.Sound(x.astype(float)/32768, sampling_frequency=SR).to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500)
    times = pitch.xs()
    hz = pitch.selected_array['frequency']
    voiced = np.zeros(len(starts), dtype=bool)
    for i,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
        f = hz[(times>=a)&(times<b)]
        voiced[i] = bool(len(f) and np.mean(f>0)>=0.5)
    weights = np.diff(edges)
    agreement = float(weights[energy==web].sum()/edges[-1])
    union = weights[energy|web].sum()
    iou = float(weights[energy&web].sum()/union) if union else np.nan
    return edges, energy, web, voiced, threshold, agreement, iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    df = pd.read_csv(META/'final_metadata.csv', dtype={'file_id':str})
    if args.limit is not None:
        df = df.head(args.limit)
    rows, segments, errors = [], [], []
    for r in tqdm(df.to_dict('records'), desc='Speech segmentation'):
        key = {k:r[k] for k in ('speaker_id','session','file_id','relative_path','method','final_path')}
        try:
            path = ROOT / Path(str(r['final_path']).replace('\\','/'))
            edges, energy, web, voiced, threshold, agreement, iou = analyze(path)
            local_rows, local_segments = [], []
            for name, mask in [('energy',energy),('webrtc',web)]:
                local_rows.append(dict(key, vad_method=name, energy_threshold_dbfs=threshold,
                                       vad_agreement=agreement, vad_iou=iou, **metrics(mask,voiced,edges)))
                for flag,a,b in runs(mask,edges):
                    local_segments.append(dict(key, algorithm=name, segment_type='speech' if flag else 'non_speech', start=a,end=b,duration=b-a))
            for flag,a,b in runs(voiced,edges):
                local_segments.append(dict(key, algorithm='praat',segment_type='voiced' if flag else 'not_voiced',start=a,end=b,duration=b-a))
            rows.extend(local_rows)
            segments.extend(local_segments)
        except Exception as exc:
            errors.append(dict(key,error=str(exc)))
    suffix = '_test' if args.limit is not None else ''
    summary = pd.DataFrame(rows)
    summary.to_csv(META/f'speech_segmentation_summary{suffix}.csv',index=False)
    pd.DataFrame(segments).to_csv(META/f'speech_segments{suffix}.csv',index=False)
    pd.DataFrame(errors,columns=['speaker_id','session','file_id','relative_path','method','final_path','error']).to_csv(META/f'speech_segmentation_errors{suffix}.csv',index=False)
    print('\n========== SPEECH SEGMENTATION ==========')
    print(f'Total files: {len(df)} | Successful: {len(rows)//2} | Failed: {len(errors)}')
    if not summary.empty:
        print(summary.groupby(['method','vad_method'])[['speech_ratio','pause_count','voiced_ratio','vad_agreement','vad_iou','no_speech']].agg(['mean','median']).to_string())
    print('Reports:',META)


if __name__ == '__main__':
    main()
