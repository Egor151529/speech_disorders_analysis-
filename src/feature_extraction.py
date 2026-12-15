"""Extract acoustic features from final TORGO recordings."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import parselmouth
from parselmouth.praat import call
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data' / 'metadata'
KEY = ['relative_path', 'method']
IDS = ['speaker_id','session','file_id','relative_path','method','final_path','microphone','gender','diagnosis']
TEMP = ['speech_duration','speech_ratio','pause_count','pause_duration_total','pause_duration_mean','pause_duration_std','pause_duration_max','leading_silence','trailing_silence','voiced_duration','voiced_ratio','unvoiced_speech_ratio','no_speech']


def stats(out, name, values, extended=False):
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    funcs = {'mean':np.mean,'std':np.std}
    if extended:
        funcs.update(median=np.median,min=np.min,max=np.max)
    for suffix, fn in funcs.items():
        out[f'{name}_{suffix}'] = float(fn(v)) if v.size else np.nan


def extract(path):
    x, sr = sf.read(path, dtype='float64')
    if sr != 16000 or x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite nonempty mono 16 kHz audio')
    out = {'duration':len(x)/sr}
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    pitch = snd.to_pitch(time_step=.01, pitch_floor=75, pitch_ceiling=500)
    f = pitch.selected_array['frequency']
    voiced = f > 0
    stats(out,'f0',f[voiced],True)
    out['praat_voiced_ratio'] = float(voiced.mean()) if len(f) else np.nan
    out['praat_voiced_duration_estimate'] = min(len(x)/sr, float(voiced.sum()*pitch.dx)) if len(f) else np.nan
    for k in ['jitter_local','shimmer_local','hnr_mean','hnr_std','intensity_mean','intensity_std']:
        out[k] = np.nan
    for k in range(1,5):
        stats(out,f'f{k}_formant',[])
    warnings = []
    def attempt(name, fn):
        try:
            fn()
        except Exception as exc:
            warnings.append(f'{name}: {exc}')
    def harmonicity():
        h = snd.to_harmonicity_cc(time_step=.01, minimum_pitch=75).values.ravel()
        stats(out,'hnr',h[h > -200])
    def intensity():
        stats(out,'intensity',snd.to_intensity(minimum_pitch=75,time_step=.01).values)
    def formants():
        fm = snd.to_formant_burg(time_step=.01,max_number_of_formants=5,maximum_formant=5500,window_length=.025,pre_emphasis_from=50)
        for k in range(1,5):
            stats(out,f'f{k}_formant',[fm.get_value_at_time(k,float(t)) for t in pitch.xs()[voiced]])
    def perturbation():
        # Longest contiguous voiced run; proxy, not a validated sustained vowel.
        cuts = np.flatnonzero(np.diff(np.r_[False,voiced,False].astype(int)))
        if not len(cuts): return
        a,b = max(zip(cuts[::2],cuts[1::2]),key=lambda p:p[1]-p[0])
        if (b-a)*pitch.dx < .15: return
        times = pitch.xs()
        start=max(0.,float(times[a]-pitch.dx/2)); end=min(len(x)/sr,float(times[b-1]+pitch.dx/2))
        part=snd.extract_part(from_time=start,to_time=end,preserve_times=False)
        pp=call(part,'To PointProcess (periodic, cc)',75,500)
        out['jitter_local']=call(pp,'Get jitter (local)',0,0,.002,1/75,1.3)
        out['shimmer_local']=call([part,pp],'Get shimmer (local)',0,0,.002,1/75,1.3,1.6)
    for name,fn in [('hnr',harmonicity),('intensity',intensity),('formants',formants),('perturbation',perturbation)]:
        attempt(name,fn)
    # Full-recording spectral features; no concatenation of speech intervals.
    n_fft=512; hop=160
    y=x.astype(np.float32)
    S=np.abs(librosa.stft(y,n_fft=n_fft,hop_length=hop,center=True))
    stats(out,'rms',librosa.feature.rms(S=S,frame_length=n_fft))
    stats(out,'zcr',librosa.feature.zero_crossing_rate(y,frame_length=n_fft,hop_length=hop))
    stats(out,'spectral_centroid',librosa.feature.spectral_centroid(S=S,sr=sr))
    stats(out,'spectral_bandwidth',librosa.feature.spectral_bandwidth(S=S,sr=sr))
    stats(out,'spectral_rolloff',librosa.feature.spectral_rolloff(S=S,sr=sr,roll_percent=.85))
    stats(out,'spectral_flatness',librosa.feature.spectral_flatness(S=S))
    power=S.astype(float)**2
    total=power.sum(axis=0)
    p=power[:,total>0]/total[total>0]
    stats(out,'spectral_entropy',-np.sum(p*np.log2(np.maximum(p,1e-300)),axis=0)/np.log2(S.shape[0]))
    mf=librosa.feature.mfcc(y=y,sr=sr,n_mfcc=14,n_fft=n_fft,hop_length=hop,n_mels=40)[1:14]
    width=min(9,mf.shape[1] if mf.shape[1]%2 else mf.shape[1]-1)
    for order,label in [(0,'mfcc'),(1,'mfcc_delta'),(2,'mfcc_delta2')]:
        arr=mf if order==0 else (librosa.feature.delta(mf,width=width,order=order) if width>=3 else np.full_like(mf,np.nan))
        for i in range(13): stats(out,f'{label}_{i+1:02d}',arr[i])
    out['feature_warning']='; '.join(warnings)
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.limit is not None and args.limit<1: parser.error('--limit must be positive')
    df=pd.read_csv(META/'final_metadata.csv',dtype={'file_id':str})
    seg=pd.read_csv(META/'speech_segmentation_summary.csv',dtype={'file_id':str})
    if df.duplicated(KEY).any() or seg.duplicated(KEY+['vad_method']).any():
        raise ValueError('Duplicate recording/method keys')
    if args.limit is not None: df=df.head(args.limit)
    for vad in ['energy','webrtc']:
        sub=seg.loc[seg.vad_method.eq(vad),KEY+TEMP].rename(columns={k:f'{vad}_{k}' for k in TEMP})
        df=df.merge(sub,on=KEY,how='left',validate='one_to_one',indicator=True)
        if not df['_merge'].eq('both').all(): raise ValueError(f'Missing {vad} segmentation rows')
        df=df.drop(columns='_merge')
    rows=[]; errors=[]
    for r in tqdm(df.to_dict('records'),desc='Feature extraction'):
        row={k:r[k] for k in IDS}
        row.update({k:r[k] for k in df.columns if k.startswith(('energy_','webrtc_'))})
        try:
            row.update(extract(ROOT/Path(str(r['final_path']).replace('\\','/'))))
            row['feature_error']=''
        except Exception as exc:
            row['feature_error']=str(exc)
            errors.append({**{k:r[k] for k in KEY},'error':str(exc)})
        rows.append(row)
    result=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan)
    suffix='_test' if args.limit is not None else ''
    path=META/f'acoustic_features{suffix}.csv'
    result.to_csv(path,index=False)
    pd.DataFrame(errors,columns=KEY+['error']).to_csv(META/f'feature_extraction_errors{suffix}.csv',index=False)
    print(f'Total: {len(result)} | Successful: {len(result)-len(errors)} | Failed: {len(errors)}')
    print('Shape:',result.shape)
    if 'feature_warning' in result: print('Rows with feature warnings:',result.feature_warning.fillna('').ne('').sum())
    print('Missing values (top 15):')
    print(result.select_dtypes(include='number').isna().sum().sort_values(ascending=False).head(15).to_string())
    print('Report:',path)

if __name__=='__main__':
    main()
