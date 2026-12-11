"""Landscape method-by-noise comparison with a clean reference per row."""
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
clean=samples[0]['clean']
assert all(np.array_equal(s['clean'],clean) for s in samples)
upper=float(np.percentile(clean,99.5))
green=LinearSegmentedColormap.from_list('green_only',[(0,0,0),(0,1,0)])
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(3,5,figsize=(18,10.125))
fig.subplots_adjust(left=.14,right=.99,top=.91,bottom=.075,hspace=.045,wspace=.04)
for row,(method,title) in enumerate(zip(['temporal','spatial','spatiotemporal'],
                                       ['Temporal','Spatial','Spatiotemporal'])):
    for col in range(5):
        ax=axes[row,col]
        a=clean if col==0 else samples[col-1][method]
        ax.imshow(a,cmap=green,vmin=0,vmax=upper,interpolation='nearest')
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values():spine.set_visible(False)
        if row==0:
            ax.set_title(['Clean','9 dB','7 dB','5 dB','3 dB'][col],fontsize=24,
                         pad=15,fontweight='bold',color='#24334b')
        if col==0:
            ax.text(-.08,.5,title,transform=ax.transAxes,ha='right',va='center',
                    fontsize=21,color='#24334b')
fig.text(.565,.965,'Three Fourier filters at four input noise levels',ha='center',
         fontsize=26,color='#24334b')
fig.text(.565,.03,'Test video 1, frame 201 (6.67 s)   •   Shared brightness scale   •   Green channel',
         ha='center',fontsize=15,color='#596579')
for ext in ['png','pdf','svg']:
    fig.savefig(OUT/f'Three_Filters_Four_Noise_Levels_With_Clean_Wide.{ext}',dpi=220,facecolor='white')
plt.close(fig)
(OUT/'wide_clean_preview_settings.json').write_text(json.dumps(dict(video=1,frame_one_based=201,
    rows=['temporal','spatial','spatiotemporal'],columns=['clean',9,7,5,3],
    clean_repeated_per_row=True,display_min=0,display_max=upper,shared_brightness_scale=True),indent=2),encoding='utf-8')
print(OUT)
