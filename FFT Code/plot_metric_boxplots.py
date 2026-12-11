"""Plot actual per-video test distributions; preserve original metric scaling."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
OUT = RESULTS / 'metric_boxplots'
METHODS = ['noisy', 'temporal', 'spatial', 'spatiotemporal']
LABELS = ['Noisy', 'Temporal FFT', 'Spatial FFT', 'Spatiotemporal FFT']
COLORS = ['#b8b8b8', '#4e79a7', '#f28e2b', '#59a14f']
TARGETS = [9, 7, 5, 3]


def draw(ax, values, key, title, ylabel, log=False):
    centers = np.arange(4) * 2.15
    offsets = np.array([-.57, -.19, .19, .57])
    for mi, method in enumerate(METHODS):
        data = [values[(gid, method, key)] for gid in range(1, 5)]
        assert all(len(x) == 80 and np.isfinite(x).all() for x in data)
        ax.boxplot(data, positions=centers + offsets[mi], widths=.31,
                   patch_artist=True, manage_ticks=False, whis=1.5,
                   boxprops=dict(facecolor=COLORS[mi], edgecolor='black', linewidth=1.1),
                   medianprops=dict(color='black', linewidth=1.4),
                   whiskerprops=dict(color='black', linewidth=1.1),
                   capprops=dict(color='black', linewidth=1.1),
                   flierprops=dict(marker='o', markersize=4, markerfacecolor='none',
                                   markeredgecolor='black', markeredgewidth=.9))
    ax.set_xticks(centers, [f'{snr} dB\n80 source videos' for snr in TARGETS])
    ax.set_xlim(centers[0] - 1.05, centers[-1] + 1.05)
    ax.set_title(title, fontsize=16, pad=14)
    ax.set_xlabel('Calibrated noisy-input SNR', labelpad=10)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', color='#ececec', linewidth=.8)
    ax.set_axisbelow(True)
    if log:
        ax.set_yscale('log')
    if key in ['sampled_ssim', 'roi_pearson_median']:
        ax.set_ylim(0, 1.025)


def main():
    OUT.mkdir(exist_ok=True)
    rows = list(csv.DictReader((RESULTS / 'all_test_metrics_four_groups.csv').open(encoding='utf-8-sig')))
    assert len(rows) == 1280
    values = {}
    for gid in range(1, 5):
        for method in METHODS:
            sub = [r for r in rows if int(r['group']) == gid and r['method'] == method]
            assert len(sub) == 80 and len({r['video'] for r in sub}) == 80
            for key in ['psnr_db', 'mse', 'sampled_ssim']:
                values[(gid, method, key)] = np.array([float(r[key]) for r in sub])

    # Match the second reference's statistic: median ROI Pearson r per video.
    # Existing roi_pearson is an ROI mean, so compute medians from saved traces.
    pearson_rows = []
    for gid in range(1, 5):
        scores = {m: [] for m in METHODS}
        for vid in range(1, 81):
            with np.load(RESULTS / f'test_group_{gid}/traces/{vid:03d}.npz') as a:
                clean = a['clean'].astype(np.float64)
                clean -= clean.mean(axis=0)
                for method in METHODS:
                    trace = a[method].astype(np.float64)
                    trace -= trace.mean(axis=0)
                    denom = np.sqrt(np.sum(clean**2, axis=0) * np.sum(trace**2, axis=0))
                    good = denom > 1e-15
                    r = np.sum(clean[:, good] * trace[:, good], axis=0) / denom[good]
                    score = float(np.median(r)) if len(r) else np.nan
                    scores[method].append(score)
                    pearson_rows.append(dict(group=gid, target_snr_db=TARGETS[gid-1], video=vid,
                        method=method, median_roi_pearson=score, finite_rois=int(good.sum()),
                        undefined_rois=int((~good).sum())))
        for method in METHODS:
            values[(gid, method, 'roi_pearson_median')] = np.array(scores[method])
        print(f'Computed median ROI Pearson for group {gid}/4', flush=True)
    with (OUT / 'median_roi_pearson_per_video.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(pearson_rows[0]))
        writer.writeheader(); writer.writerows(pearson_rows)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.labelsize': 12, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    specs = [
        ('psnr_db', 'Full-video PSNR (higher is better)', 'PSNR (dB), data_range = 1', False,
         'All 5120 frames per video; intensity / 22208; floating-point filter outputs; data_range = 1.'),
        ('mse', 'Full-video MSE (lower is better)', 'MSE of scaled intensity (log scale)', True,
         'All 5120 frames per video; intensity / 22208; logarithmic y-axis; original MSE values retained.'),
        ('sampled_ssim', 'Sampled-frame SSIM (higher is better)', 'Mean SSIM per video', False,
         '20 uniformly sampled frames per video; Gaussian 11 x 11 window; data_range = 1.'),
        ('roi_pearson_median', 'Calcium-trace fidelity versus clean video ROI trace',
         'Median ROI Pearson r per video', False,
         'All 5120 frames; annotated cell masks; one median ROI Pearson r per video; no min-max normalization needed for Pearson.')]
    handles = [Patch(facecolor=c, edgecolor='black', label=l) for c, l in zip(COLORS, LABELS)]
    for key, title, ylabel, log, footer in specs:
        fig, ax = plt.subplots(figsize=(15.6, 8.4))
        draw(ax, values, key, title, ylabel, log)
        fig.subplots_adjust(left=.085, right=.985, top=.91, bottom=.26)
        fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .09),
                   ncol=4, frameon=False, fontsize=12)
        fig.text(.5, .055, footer, ha='center', fontsize=9, color='#555555')
        fig.text(.5, .025,
                 'Each box: 80 videos. Box: Q1-Q3; black line: median; whiskers: 1.5 IQR; circles: outliers.',
                 ha='center', fontsize=9, color='#555555')
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(OUT / f'{key}_boxplot.{ext}', dpi=220, facecolor='white')
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    for ax, (key, title, ylabel, log, _) in zip(axes, specs[:3]):
        draw(ax, values, key, title, ylabel, log)
        ax.tick_params(axis='x', labelsize=9)
    fig.subplots_adjust(left=.055, right=.99, top=.88, bottom=.29, wspace=.30)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .10), ncol=4, frameon=False)
    fig.text(.5, .05, '80 test videos per box. MSE/PSNR: all 5120 frames. SSIM: 20 sampled frames. MSE uses a logarithmic y-axis.',
             ha='center', fontsize=10, color='#555555')
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(OUT / f'PSNR_MSE_SSIM_combined.{ext}', dpi=220, facecolor='white')
    plt.close(fig)
    metadata = dict(source='results/all_test_metrics_four_groups.csv and results/test_group_*/traces/*.npz',
        videos_per_box=80, total_metric_records=len(rows), reference_intensity_scale=22208,
        psnr_data_range=1, ssim_frames_per_video=20,
        predictions_clipped_for_metrics=False, whiskers='1.5 IQR',
        pearson_aggregation='median of valid ROI Pearson coefficients per video; differs from existing ROI mean column',
        undefined_roi_correlations=sum(r['undefined_rois'] for r in pearson_rows),
        reference_screenshot_difference='Screenshot uses /65535 and clipped predictions; these plots preserve the established FFT metric convention. Do not directly compare absolute PSNR between protocols.')
    (OUT / 'plot_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(f'Finished: {OUT}', flush=True)


if __name__ == '__main__':
    main()
