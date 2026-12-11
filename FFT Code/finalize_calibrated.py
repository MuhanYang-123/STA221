"""Audit and explain the fully rerun calibrated-noise experiment."""
import ast
import csv
import hashlib
import json
import zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from calibrated_common import HERE,GROUPS,METHODS,atomic_json


def main():
    out=HERE/'results'
    dev=json.loads((out/'development_completion.json').read_text())
    test=json.loads((out/'test_completion.json').read_text())
    selected=json.loads((out/'selected_parameters.json').read_text())
    test_cfg=json.loads((out/'test_config.json').read_text())
    assert test_cfg['selected_parameters']==selected
    assert dev['videos']==300 and dev['metric_rows']==4800
    assert test['base_videos']==80 and test['metric_rows']==1280 and test['total_condition_frames']==1638400
    train_cal=json.loads((out/'all_300_calibration_records.json').read_text())
    test_cal=json.loads((out/'all_test_calibration_records.json').read_text())
    assert len(train_cal)==1200 and len(test_cal)==320
    for c in [*train_cal,*test_cal]:assert abs(c['snr_db']-c['target_snr_db'])<=.01
    for group in GROUPS:
        folder=out/f"test_group_{group['group']}"
        assert len(list((folder/'checkpoints').glob('*.json')))==80
        assert len(list((folder/'traces').glob('*.npz')))==80
    atomic_json(out/'completion_audit.json',dict(development_videos=300,test_videos=80,groups=4,
        development_calibrations=1200,test_calibrations=320,
        development_metric_rows=4800,test_metric_rows=1280,
        candidate_records_including_noisy_baseline=14400,
        test_condition_frames=1638400,
        maximum_development_snr_error_db=max(abs(c['snr_db']-c['target_snr_db']) for c in train_cal),
        maximum_test_snr_error_db=max(abs(c['snr_db']-c['target_snr_db']) for c in test_cal)))
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,cal,title in zip(axes,[train_cal,test_cal],['300 development/validation movies','80 test movies']):
        rng=np.random.default_rng(1)
        ax.scatter([c['group']+rng.uniform(-.13,.13) for c in cal],
                   [c['snr_db']-c['target_snr_db'] for c in cal],s=8,alpha=.35)
        ax.axhline(.01,color='#A33B2E',linestyle='--');ax.axhline(-.01,color='#A33B2E',linestyle='--')
        ax.axhline(0,color='#777777',linewidth=.6)
        ax.set(title=title,xlabel='Noise group',ylabel='Measured SNR - target (dB)',ylim=(-.012,.012))
        ax.set_xticks([1,2,3,4])
    fig.tight_layout();fig.savefig(out/'snr_calibration_errors.png',dpi=170);plt.close(fig)
    green=LinearSegmentedColormap.from_list('scientific_green',[(0,0,0),(0,1,0)])
    fig,axes=plt.subplots(4,5,figsize=(16,13))
    examples=[np.load(out/f"test_group_{g['group']}"/'example_frames.npz') for g in GROUPS]
    maximum=float(np.percentile(examples[0]['clean'],99.5))
    for row,(group,example) in enumerate(zip(GROUPS,examples)):
        for col,name in enumerate(['clean',*METHODS]):
            ax=axes[row,col];ax.imshow(example[name],cmap=green,vmin=0,vmax=maximum)
            ax.set_xticks([]);ax.set_yticks([])
            if row==0:ax.set_title(name,fontsize=14)
            if col==0:ax.set_ylabel(f"Group {group['group']}\n{group['target_snr_db']} dB input",fontsize=12)
    fig.suptitle('Test video 1, frame 201; same green display range in every panel')
    fig.tight_layout();fig.savefig(out/'four_group_comparison_green.png',dpi=150);plt.close(fig)
    for example in examples:example.close()
    fig,axes=plt.subplots(4,1,figsize=(13,12))
    for ax,group in zip(axes,GROUPS):
        with np.load(out/f"test_group_{group['group']}"/'traces/001.npz') as tr:
            for name in ['noisy','spatial','spatiotemporal','temporal','clean']:
                ax.plot(np.arange(600)*float(tr['dt']),tr[name][:600,0],label=name,
                        alpha=.4 if name in ['noisy','spatial'] else 1,linewidth=1)
        ax.set(title=f"Calibrated {group['target_snr_db']} dB: video 1, annotated ROI 1",ylabel='Scaled intensity')
        ax.legend(ncol=5,fontsize=8)
    axes[-1].set_xlabel('Time (s)');fig.tight_layout();fig.savefig(out/'four_group_traces.png',dpi=150);plt.close(fig)
    search=list(csv.DictReader((out/'development_all_candidates.csv').open(encoding='utf-8-sig')))
    fig,axes=plt.subplots(1,4,figsize=(15,4))
    for ax,group in zip(axes,GROUPS):
        matrix=np.array([[np.mean([float(r['mse']) for r in search if int(r['group'])==group['group'] and r['method']=='spatiotemporal' and float(r['bt'])==bt and float(r['bs'])==bs]) for bs in [.16,.32]] for bt in [.03,.06,.12,.24]])
        ax.imshow(matrix,cmap='viridis',aspect='auto')
        ax.set(title=f"Group {group['group']}: empirical MSE",xlabel='Spatial bandwidth',ylabel='Temporal bandwidth')
        ax.set_xticks([0,1],['0.16','0.32']);ax.set_yticks([0,1,2,3],['0.03','0.06','0.12','0.24'])
        best=np.unravel_index(np.argmin(matrix),matrix.shape)
        for i in range(4):
            for j in range(2):ax.text(j,i,f'{matrix[i,j]:.2e}'+(' *' if (i,j)==best else ''),ha='center',va='center',color='white',fontsize=8)
    fig.tight_layout();fig.savefig(out/'parameter_search_heatmaps.png',dpi=170);plt.close(fig)
    cn={'noisy':'带噪输入','temporal':'时间滤波','spatial':'空间滤波','spatiotemporal':'时空滤波'}
    summary=test['summary']
    lines=['# 实验五：SNR校准加噪后，从头重新选参与测试','',
        '本轮与实验四分开保存。使用实际校准、取整、截断后的输入，不复用实验四的解析预期MSE或已选参数。',
        '','## 噪声与校准定义','',
        'E = g Poisson(X/g) - X + N(0,sigma²)。',
        'Y = clip(rint(X + alpha E),0,65535)，X为原始uint16 TIFF亮度。',
        '四组目标SNR/g/sigma：9/120/480，7/160/600，5/200/720，3/240/840。sigma是标准差。',
        'SNR = 10log10(mean(X²)/mean((Y-X)²))，不减均值；在最终取整、截断结果上校准。',
        '每个开发/验证视频用全部600帧，每个测试视频用全部5120帧拟合alpha，容差±0.01dB。',
        'numpy.rint为最近整数、半整数取偶。基础噪声以float32保存/使用，alpha计算与量化用float64。',
        '本实现遵循已接受demo的明确口径；没有组员的完整代码，不能保证其RNG或其他SNR定义逐像素相同。',
        '','## 数据与参数开发','',
        '300视频沿用240开发/60验证划分。240视频×4组，在全部600帧和所有像素上搜索14组候选。',
        '每类方法按开发集平均实际图像MSE选参。60验证仅评价；80测试不调滤波参数。',
        'alpha是构造合成输入的噪声条件，不是测试阶段拟合的去噪参数。',
        '时间候选0.03/0.06/0.12/0.24 cycles/frame，空间候选0.16/0.32 cycles/pixel。',
        '逐视频保留alpha、SNR、均值偏差、越界比例和搜索指标。没有采用旧的零均值独立噪声风险捷径。',
        '归一化仍除以固定22208；输入量化为uint16，滤波输出保留浮点值；PSNR/SSIM固定data_range=1。',
        '','## 校准检查','',
        f"开发/验证1200个条件最大SNR误差：{max(abs(c['snr_db']-c['target_snr_db']) for c in train_cal):.6f} dB。",
        f"测试320个条件最大SNR误差：{max(abs(c['snr_db']-c['target_snr_db']) for c in test_cal):.6f} dB。",
        '所有条件均在±0.01dB内。low/high_clip_fraction记录取整前连续值越界比例。']
    for group in GROUPS:
        gid=group['group'];lines+=['',f"## Group {gid}：目标 {group['target_snr_db']} dB",'',
            '| 方法 | 时间尺度 | 空间尺度 |','|---|---:|---:|']
        for method in METHODS[1:]:
            p=selected[str(gid)][method];lines.append(f"| {cn[method]} | {p['bt']} | {p['bs']} |")
        lines+=['','| 方法 | PSNR dB ↑ | SSIM ↑ | ROI RMSE ↓ | 峰值误差 ↓ | RMSE改善视频数 |','|---|---:|---:|---:|---:|---:|']
        subset=[r for r in summary if r['group']==gid]
        for r in subset:lines.append(f"| {cn[r['method']]} | {r['psnr_db_mean']:.3f} | {r['sampled_ssim_mean']:.4f} | {r['roi_rmse_mean']:.6f} | {r['roi_peak_absolute_error_mean']:.6f} | {r['videos_with_improved_roi_rmse']}/80 |")
        image=max(subset,key=lambda r:r['psnr_db_mean'])
        trace=min(subset,key=lambda r:r['roi_rmse_mean'])
        lines+=['',f"该组平均PSNR最佳：{cn[image['method']]}；平均曲线RMSE最低：{cn[trace['method']]}。"]
    lines+=['','## 评价口径与限制','',
        '80测试视频×5120帧×4组，共1638400个条件帧；不是320个不同的基础视频。',
        '使用真实mask_gt，共7420个标注区域，每组重复评价。MSE/PSNR/曲线指标用全部帧，SSIM每视频20帧。',
        '指标先在每视频内计算，再对视频等权平均；CSV包含标准差。',
        'ROI曲线对照干净视频同一掩膜的亮度均值；与trace_gt生物模拟活动另算Pearson。',
        '峰值误差是各ROI整段最高亮度之差，不是逐事件峰值恢复率。',
        '取整截断后的噪声可有偏，不再是原始零均值混合噪声；这就是本轮必须重新实际选参的原因。',
        '输入TIFF继续按干净参考处理，测试首帧与模拟baseim的量化关系已验证，但非全部生成流程证明。',
        '训练与测试在视野/模拟来源层面的独立性未证明；本轮未用测试结果调参。',
        '候选网格有限，不声明全局最优；未运行DeepCAD或监督方法，不能声称优于它们。',
        '没有保存320份大型完整带噪/去噪TIFF；用种子、alpha和代码可复现输入。保存了全部ROI曲线。']
    (out/'完整实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    brief=['# 校准噪声实验完成摘要','',
        '300个视频已重新选参/验证，80个测试视频的四组全量测试已完成；旧实验不覆盖。',
        '每个视频都在取整、截断后的输入上校准到目标SNR±0.01dB。',
        '','| 组 | 目标SNR | 实测均值SNR | PSNR最佳方法 | 最佳PSNR | 曲线RMSE最低方法 | 最低RMSE |',
        '|---|---:|---:|---|---:|---|---:|']
    for group in GROUPS:
        sub=[r for r in summary if r['group']==group['group']]
        image=max(sub,key=lambda r:r['psnr_db_mean']);trace=min(sub,key=lambda r:r['roi_rmse_mean'])
        brief.append(f"| {group['group']} | {group['target_snr_db']} | {image['measured_input_snr_db_mean']:.4f} | {cn[image['method']]} | {image['psnr_db_mean']:.3f} | {cn[trace['method']]} | {trace['roi_rmse_mean']:.6f} |")
    brief+=['','完整报告：results/完整实验报告.md。',
        '逐视频测试：results/all_test_metrics_four_groups.csv（1280行）。',
        '测试汇总：results/test_summary_four_groups.csv。',
        '300视频结果：results/all_300_selected_metrics.csv（4800行）。',
        '候选搜索：results/development_all_candidates.csv（14400行，含带噪基线）。',
        '参数：results/selected_parameters.json。',
        '校准记录：results/all_300_calibration_records.json、all_test_calibration_records.json。',
        '对比图：results/four_group_comparison_green.png、four_group_traces.png、test_metrics_by_snr.png。',
        '完整ROI曲线：results/test_group_1…4/traces。',
        '代码与汇总包不含原始视频、大型ROI曲线、MP4和demo噪声缓存。']
    (HERE/'结果摘要.md').write_text('\n'.join(brief)+'\n',encoding='utf-8')
    for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    atomic_json(out/'source_hashes.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    archive=HERE/'FFT_SNR校准_代码与汇总.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(HERE.rglob('*')):
            if not p.is_file() or p.suffix in ['.zip','.mp4','.npz','.dat'] or '__pycache__' in p.parts or 'traces' in p.parts or 'scratch' in p.parts:continue
            z.write(p,p.relative_to(HERE).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('Audited, rendered scientific figures, wrote reports and source archive.',flush=True)


if __name__=='__main__':main()
