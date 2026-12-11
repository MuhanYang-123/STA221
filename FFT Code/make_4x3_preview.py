"""Twelve real denoising examples, with a common frame and display scale."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE=Path(__file__).resolve().parent
OUT=HERE/'results/preview_4noise_3methods'
OUT.mkdir(exist_ok=True)
samples=[]
for gid in range(1,5):
    with np.load(HERE/f'results/test_group_{gid}/example_frames.npz') as f:
        samples.append({k:f[k].copy() for k in f.files})
for s in samples[1:]:assert np.array_equal(s['clean'],samples[0]['clean'])
upper=float(np.percentile(samples[0]['clean'],99.5))
green=LinearSegmentedColormap.from_list('green_only',[(0,0,0),(0,1,0)])
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(4,3,figsize=(12.8,13.5))
fig.subplots_adjust(left=.145,right=.985,top=.91,bottom=.06,hspace=.055,wspace=.035)
methods=['temporal','spatial','spatiotemporal']
names=['Temporal','Spatial','Spatiotemporal']
for row,snr in enumerate([9,7,5,3]):
    for col,method in enumerate(methods):
        ax=axes[row,col]
        ax.imshow(samples[row][method],cmap=green,vmin=0,vmax=upper,interpolation='nearest')
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        if row==0:ax.set_title(names[col],fontsize=23,pad=15,fontweight='bold',color='#24334b')
        if col==0:ax.set_ylabel(f'{snr} dB',rotation=0,fontsize=26,labelpad=43,va='center',color='#24334b')
fig.text(.565,.973,'Four noise levels, three Fourier filters',ha='center',fontsize=24,color='#24334b')
fig.text(.565,.027,'Test video 1, frame 201 (6.67 s) | Shared brightness scale | Green channel',
         ha='center',fontsize=14,color='#596579')
for ext in ['png','pdf','svg']:
    fig.savefig(OUT/f'Four_Noise_Levels_Three_Filters_Green.{ext}',dpi=220,facecolor='white')
plt.close(fig)
(OUT/'preview_settings.json').write_text(json.dumps(dict(
    video=1,frame_one_based=201,time_seconds=200/30,rows_input_snr_db=[9,7,5,3],
    columns=methods,display_min=0,display_max=upper,
    shared_display_scale=True,source='results/test_group_*/example_frames.npz',
    green_channel_only=True),indent=2),encoding='utf-8')
print(OUT)
