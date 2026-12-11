"""Export the first 30 seconds of test video 1 as a five-panel H.264 MP4."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'实验三_80个测试视频/video_packages'))
import imageio_ffmpeg
from fft_core import filter_axis,spatial_filter
from calibrated_common import GROUPS,SCALE,load_raw,base_noise,quantize


def export_group(group,parameters,green=True):
    folder=HERE/'results'/f"test_group_{group['group']}"
    folder.mkdir(exist_ok=True)
    suffix='_Green' if green else ''
    output=folder/f"test_video1_group{group['group']}_SNR{group['target_snr_db']}dB_30s_English{suffix}.mp4"
    im=Image.open(HERE.parent/'test_data/tif_file/Train_video_75um_1.tif')
    fit=json.loads((folder/'calibration/001.json').read_text())
    alpha=fit['alpha']
    cached=HERE.parent/'加噪校准Demo/cache'/f"noise_group{group['group']}_float32.dat"
    if cached.exists():
        residual=np.memmap(cached,mode='r',dtype=np.float32,shape=(5120,250,250))
    else:
        raw_full=load_raw(HERE.parent/'test_data/tif_file/Train_video_75um_1.tif')
        residual=base_noise(raw_full,1,group,domain=5)
        del raw_full
    scale=SCALE;fps=30;duration=30;n=fps*duration
    # Fixed display window, estimated from clean reference only; no framewise scaling.
    samples=[]
    for k in range(0,n,30):
        im.seek(k);samples.append(np.asarray(im,dtype=np.float32).copy()/scale)
    upper=float(np.percentile(np.stack(samples),99.5));lower=0.
    width,height=1600,424
    font_path=next((p for p in [Path('C:/Windows/Fonts/msyh.ttc'),Path('/System/Library/Fonts/Supplemental/Arial.ttf'),Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')] if p.exists()),None)
    font=ImageFont.truetype(str(font_path),21) if font_path else ImageFont.load_default(size=21)
    small=ImageFont.truetype(str(font_path),18) if font_path else ImageFont.load_default(size=18)
    labels=['Clean Reference','Noisy Input','Temporal Filter','Spatial Filter','Spatiotemporal Filter']
    command=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error',
        '-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
        '-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','18',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
    encoder=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        for start in range(0,n,256):
            end=min(n,start+256);lo=max(0,start-32);hi=min(im.n_frames,end+32)
            frames=[]
            for k in range(lo,hi):
                im.seek(k);frames.append(np.asarray(im,dtype=np.float32).copy())
            raw=np.stack(frames)
            clean=raw/scale
            noisy=quantize(raw,residual[lo:hi],alpha).astype(np.float32)/scale
            temporal=filter_axis(noisy,parameters['temporal']['bt'],0);core=slice(start-lo,end-lo)
            joint=temporal if parameters['temporal']['bt']==parameters['spatiotemporal']['bt'] else filter_axis(noisy,parameters['spatiotemporal']['bt'],0)
            arrays=[clean[core],noisy[core],temporal[core],
                    spatial_filter(noisy[core],parameters['spatial']['bs']),spatial_filter(joint[core],parameters['spatiotemporal']['bs'])]
            for j,k in enumerate(range(start,end)):
                canvas=Image.new('RGB',(width,height),(18,20,25));draw=ImageDraw.Draw(canvas)
                draw.text((18,8),f"Video 1 | Group {group['group']} | Target {group['target_snr_db']} dB | g={group['g']}, sigma={group['sigma']} | alpha={alpha:.4f}",font=font,fill='white')
                draw.text((1170,10),f'Time {k/fps:05.2f} s  |  Frame {k+1}/900',font=small,fill='white')
                for column,(label,a) in enumerate(zip(labels,arrays)):
                    draw.text((column*320+12,43),label,font=font,fill='white')
                    pixels=(np.clip((a[j]-lower)/(upper-lower),0,1)*255).astype(np.uint8)
                    gray=Image.fromarray(pixels).resize((320,320),Image.Resampling.BILINEAR)
                    if green:
                        zero=Image.new('L',gray.size,0)
                        tile=Image.merge('RGB',(zero,gray,zero))
                    else:
                        tile=gray.convert('RGB')
                    canvas.paste(tile,(column*320,72))
                draw.text((18,398),'SNR calibrated AFTER rounding/clipping on all 5120 frames | Shared display scale | First 30 seconds | Frozen FFT parameters',font=small,fill=(210,214,222))
                if k==200:canvas.save(folder/f'video_preview_English{suffix}.png')
                encoder.stdin.write(np.asarray(canvas).tobytes())
            print(f'Encoded {end}/900 frames',flush=True)
        encoder.stdin.close();stderr=encoder.stderr.read().decode(errors='replace');code=encoder.wait()
        if code:raise RuntimeError(stderr)
    except Exception:
        encoder.kill();encoder.wait();raise
    finally:im.close()
    # Decode once to verify that the finished MP4 is readable.
    check=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-i',str(output),'-f','null','-'],capture_output=True)
    if check.returncode:raise RuntimeError(check.stderr.decode(errors='replace'))
    (folder/f'video_settings_English{suffix}.json').write_text(json.dumps(dict(
        video=1,frames=900,fps=30,duration_seconds=30,display_min=lower,
        display_max=upper,scale=scale,noise_group=group,calibration=fit,parameters=parameters,
        panels=labels,image_channel_mapping='R=0, G=intensity, B=0' if green else 'grayscale RGB',
        output_bytes=output.stat().st_size),ensure_ascii=False,indent=2),encoding='utf-8')
    print(str(output),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--grayscale',action='store_true',help='Use grayscale instead of the default green scientific panels.')
    args=parser.parse_args()
    selected=json.loads((HERE/'results/selected_parameters.json').read_text())
    for group in GROUPS:
        export_group(group,selected[str(group['group'])],green=not args.grayscale)
