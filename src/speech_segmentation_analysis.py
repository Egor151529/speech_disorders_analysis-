from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['baseline', 'spectral_gating', 'spectral_subtraction']
VADS = ['energy', 'webrtc']
METRICS = ['speech_ratio', 'pause_count', 'pause_duration_mean', 'pause_duration_total', 'voiced_ratio']

def overlap(a, b):
    a, b = sorted(a), sorted(b)
    i = j = 0
    inter = 0.0
    while i < len(a) and j < len(b):
        x, y = a[i]; u, v = b[j]
        inter += max(0, min(y,v)-max(x,u))
        if y < v: i += 1
        else: j += 1
    union = sum(y-x for x,y in a)+sum(y-x for x,y in b)-inter
    return inter/union if union > 0 else np.nan

def main(root=ROOT, waveforms=True):
    meta = root/'data/metadata'
    out = meta/'speech_segmentation_analysis'
    plots = root/'results/plots/speech_segmentation'
    out.mkdir(parents=True, exist_ok=True); plots.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(meta/'speech_segmentation_summary.csv', dtype={'file_id':str})
    t = pd.read_csv(meta/'speech_segments.csv', dtype={'file_id':str})
    key = ['relative_path','method','vad_method']
    if s.duplicated(key).any(): raise ValueError('Duplicate summary keys')
    if not s.groupby('relative_path').size().eq(6).all(): raise ValueError('Incomplete groups')
    s.groupby(['method','vad_method'])[METRICS+['vad_agreement','vad_iou']].agg(['count','mean','median','std']).to_csv(out/'summary.csv')
    s.groupby(['speaker_id','method','vad_method'])[METRICS+['vad_iou']].agg(['count','mean','median']).to_csv(out/'by_speaker.csv')
    intervals = {k:list(zip(g.start,g.end)) for k,g in t[t.segment_type=='speech'].groupby(['relative_path','method','algorithm'])}
    rows=[]
    for (path,vad),g in s.groupby(['relative_path','vad_method']):
        g=g.set_index('method')
        for a,b in combinations(METHODS,2):
            x,y=g.loc[a],g.loc[b]
            r=dict(relative_path=path,speaker_id=x.speaker_id,session=x.session,file_id=x.file_id,vad_method=vad,reference=a,comparison=b)
            for m in METRICS: r['delta_'+m]=y[m]-x[m]
            r['speech_iou']=overlap(intervals.get((path,a,vad),[]),intervals.get((path,b,vad),[]))
            r['flag_ratio']=abs(r['delta_speech_ratio'])>0.20
            r['flag_iou']=r['speech_iou']<0.5
            r['has_anomaly']=r['flag_ratio'] or r['flag_iou']
            rows.append(r)
    p=pd.DataFrame(rows); p.to_csv(out/'paired_comparison.csv',index=False)
    p[p.has_anomaly].to_csv(out/'anomalies.csv',index=False)
    agg=p.groupby(['reference','comparison','vad_method']).agg(total=('has_anomaly','size'),ratio_flags=('flag_ratio','sum'),iou_flags=('flag_iou','sum'),anomalies=('has_anomaly','sum'),mean_delta=('delta_speech_ratio','mean'),median_iou=('speech_iou','median'))
    agg.to_csv(out/'paired_summary.csv'); print(agg.to_string())
    p.groupby(['speaker_id','reference','comparison','vad_method'])[['flag_ratio','flag_iou','has_anomaly']].agg(['count','sum','mean']).to_csv(out/'paired_by_speaker.csv')
    for m in METRICS+['vad_iou']:
        fig,ax=plt.subplots(figsize=(11,5))
        groups=[s.loc[(s.method==a)&(s.vad_method==v),m].dropna() for a in METHODS for v in VADS]
        ax.boxplot(groups); ax.set_xticks(range(1,7),[a.replace('_',' ')+'\n'+v for a in METHODS for v in VADS]); ax.set_ylabel(m); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(plots/f'{m}.png',dpi=150); plt.close(fig)
    errors=[]
    if waveforms:
        examples=p[(p.reference=='baseline') & (p.vad_method=='webrtc')].copy()
        examples['severity']=examples.delta_speech_ratio.abs()
        paths=examples.sort_values('severity',ascending=False).relative_path.drop_duplicates().head(8)
        for n,path in enumerate(paths):
            fig,axes=plt.subplots(3,1,figsize=(13,8),sharex=True)
            try:
                for ax,method in zip(axes,METHODS):
                    row=s[(s.relative_path==path)&(s.method==method)].iloc[0]
                    x,sr=sf.read(root/Path(row.final_path.replace('\\','/')))
                    ax.plot(np.arange(len(x))/sr,x,color='gray',linewidth=.5)
                    lim=max(float(np.max(np.abs(x))),.01); ax.set_ylim(-lim*1.6,lim*1.6)
                    g=t[(t.relative_path==path)&(t.method==method)]
                    for alg,kind,level,color in [('energy','speech',1.25,'tab:blue'),('webrtc','speech',-1.25,'tab:orange'),('praat','voiced',1.45,'tab:green')]:
                        q=g[(g.algorithm==alg)&(g.segment_type==kind)]
                        ax.hlines(np.full(len(q),level*lim),q.start,q.end,color=color,linewidth=4,label=alg)
                    ax.set_title(method); ax.legend(loc='upper right',ncol=3,fontsize=8)
                axes[-1].set_xlabel('Time, s'); fig.suptitle(path); fig.tight_layout(); fig.savefig(plots/f'example_{n+1:02d}.png',dpi=150)
            except Exception as e: errors.append({'relative_path':path,'error':str(e)})
            finally: plt.close(fig)
    pd.DataFrame(errors,columns=['relative_path','error']).to_csv(out/'plot_errors.csv',index=False)
    print(f'Paired rows: {len(p)} | Plot errors: {len(errors)}\nReports: {out}\nPlots: {plots}')

if __name__=='__main__':
    main()
