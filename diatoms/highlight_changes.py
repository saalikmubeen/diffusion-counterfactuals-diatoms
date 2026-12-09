"""Make visible what a counterfactual really changed.

One row per counterfactual:
  original | target species (microscope image) | counterfactual image | difference | changes outlined | [classifier push]

- difference: |counterfactual - original| per pixel (mean over RGB, lightly smoothed). Same colour scale
  for every row of the run (printed when the script runs), so edit sizes are comparable.
- changes outlined: the counterfactual with red contours around the regions that changed most in that image
  (difference smoothed by --outline_sigma, above --level x its 99.5th percentile and above --floor,
  specks < --min_area dropped).
- classifier push (only with --grad_logs from a --log_gradients run, see diatoms/gradient_maps.py):
  where the classifier asked for changes, summed over all DVCE steps.

Writes one figure per source diatom (<out_dir>/NNN.png, two rows: target 1 and target 2) and
<out_dir>/overview.png with the counterfactuals given by --overview.

  python diatoms/highlight_changes.py --pth <run>/wid_0_2/302.pth <run>/wid_1_2/300.pth \
      --out_dir results/dvce/highlight/full_r50eps1_ftv2
  python diatoms/highlight_changes.py --pth <run>/wid_0_1/100.pth --grad_logs <run>/wid_0_1/gradient_logs \
      --out_dir results/dvce/highlight/gradlog50
"""
import argparse
import csv
import glob
import os
import sys
import zlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_classifier import DATA_NATIVE  # noqa: E402


def load_runs(pths):
    ds = [torch.load(p, map_location='cpu') for p in pths]
    x = torch.cat([d['gt_imgs'].float() for d in ds]).mean(1).numpy()
    cf = torch.cat([d['counterfactuals'][:, 0, 0].float().clamp(0, 1) for d in ds]).mean(1).numpy()
    y = torch.cat([d['gt_labels'][:len(d['gt_imgs'])] for d in ds]).numpy()
    t = torch.cat([d['targets'] for d in ds]).numpy()
    p_in = torch.cat([d['in_probabilities'][:, 0, 0] for d in ds])
    p_out = torch.cat([d['out_probabilities'][:, 0, 0] for d in ds])
    idx = np.arange(len(t))
    return x, cf, y, t, p_in[idx, t].numpy(), p_out[idx, t].numpy()


def load_push(log_dir, x):
    maps = []
    for f in sorted(glob.glob(os.path.join(log_dir, 'batch_*.pth'))):
        d = torch.load(f, map_location='cpu')
        G = d['grad_class'].float()
        G = (G / G.flatten(2).norm(dim=2)[..., None, None].clamp_min(1e-20)).abs().sum(0).numpy()  # (B,H,W)
        for b in range(G.shape[0]):
            k = len(maps)
            assert np.abs(d['init_image'][b].float().mean(0).numpy() - x[k]).max() < 1e-2, \
                f'gradient log {k} does not match counterfactual {k} of --pth'
            maps.append(ndimage.gaussian_filter(G[b], 4))
    assert len(maps) == len(x), f'{len(maps)} gradient maps for {len(x)} counterfactuals'
    return maps


def target_photo(species, pool):
    paths = sorted(pool.get(species, []))
    if not paths:
        return None
    # seeded per species: a species always gets the same photo
    pick = paths[np.random.default_rng(zlib.crc32(species.encode())).integers(len(paths))]
    return np.asarray(Image.open(os.path.join(DATA_NATIVE, pick)).convert('L'))


def changed_region(absdiff, sigma, level, floor, min_area):
    """Regions that changed most in this image: strongly smoothed change above level x its own 99.5th
    percentile (and above floor, so near-unchanged images get no outline), without specks < min_area."""
    sm = ndimage.gaussian_filter(absdiff, sigma)
    m = sm > max(level * np.quantile(sm, 0.995), floor)
    lab, n = ndimage.label(m)
    if n:
        area = ndimage.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.flatnonzero(area >= min_area))
    return m.astype(float)


def draw(rows, push, classes, vmax, out, title=None, labels=None):
    n_col = 6 if push is not None else 5
    heads = ['original', 'target species\n(microscope image)', 'counterfactual image',
             'difference', 'counterfactual explanation\n(changes outlined)']
    if push is not None:
        heads.append('classifier push\n(all DVCE steps)')
    fig, ax = plt.subplots(len(rows), n_col, figsize=(n_col * 2.3, len(rows) * 2.55), squeeze=False)
    for r, row in enumerate(rows):
        a = ax[r]
        a[0].imshow(row['x'], cmap='gray', vmin=0, vmax=1)
        lab = f"{classes[row['y']]} -> {classes[row['t']]}"
        if labels:
            lab += f"\n({labels[row['k'] % len(labels)]})"
        a[0].set_ylabel(lab, fontsize=9)
        if row['ref'] is not None:
            a[1].imshow(row['ref'], cmap='gray', vmin=0, vmax=255)
        a[1].set_xlabel(classes[row['t']], fontsize=8)
        a[2].imshow(row['cf'], cmap='gray', vmin=0, vmax=1)
        a[2].set_xlabel(f"p({classes[row['t']]}) {row['p_in']:.2f} -> {row['p_out']:.2f}", fontsize=8)
        a[3].imshow(row['diff'], cmap='magma', vmin=0, vmax=vmax)
        a[4].imshow(row['cf'], cmap='gray', vmin=0, vmax=1)
        if row['region'].any():
            a[4].contourf(row['region'], levels=[0.5, 1.5], colors=['red'], alpha=0.18)
            a[4].contour(row['region'], levels=[0.5], colors=['red'], linewidths=1.2)
        if push is not None:
            pm = push[row['k']]
            a[5].imshow(row['x'], cmap='gray', vmin=0, vmax=1)
            a[5].imshow(np.clip(pm / max(np.quantile(pm, 0.99), 1e-12), 0, 1), cmap='jet', alpha=0.5)
        for c in range(n_col):
            a[c].set_xticks([]); a[c].set_yticks([])
            for s in a[c].spines.values():
                s.set_visible(False)
            if r == 0:
                a[c].set_title(heads[c], fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pth', nargs='+', required=True, help='.pth files of one run, in order')
    ap.add_argument('--grad_logs', help='gradient_logs/ of the same run (optional, adds the push column)')
    ap.add_argument('--ckpt', default='DiatlasModels/r50madry_random_eps1.0/best.pt', help='for class names')
    ap.add_argument('--sigma', type=float, default=1.5, help='smoothing of the difference map (pixels)')
    ap.add_argument('--outline_sigma', type=float, default=4, help='smoothing before outlining (pixels)')
    ap.add_argument('--level', type=float, default=0.5,
                    help='outline threshold: fraction of the image\'s 99.5th percentile of the smoothed change')
    ap.add_argument('--floor', type=float, default=0.03, help='never outline changes smaller than this')
    ap.add_argument('--min_area', type=int, default=60, help='drop outlined regions smaller than this (pixels)')
    ap.add_argument('--overview', type=int, nargs='+', default=[0, 6, 14, 30, 41, 52],
                    help='counterfactual indices for overview.png')
    ap.add_argument('--pair_labels', nargs=2, help='labels of target 1 and target 2, e.g. "expert look-alike" "random"')
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    classes = torch.load(args.ckpt, map_location='cpu')['classes']

    x, cf, y, t, p_in, p_out = load_runs(args.pth)
    push = load_push(args.grad_logs, x) if args.grad_logs else None
    diff = np.stack([ndimage.gaussian_filter(np.abs(cf[k] - x[k]), args.sigma) for k in range(len(x))])
    vmax = float(np.quantile(diff, 0.999))      # common colour scale for the whole run
    absdiff = np.abs(cf - x)

    with open(os.path.join(DATA_NATIVE, 'splits_random.csv')) as f:
        pool = {}
        for r in csv.DictReader(f):
            if r['split_random'] == 'train' and r['species_code']:
                pool.setdefault(r['species_code'], []).append(r['path'])
    refs = {}
    rows = []
    for k in range(len(x)):
        sp = classes[t[k]]
        if sp not in refs:
            refs[sp] = target_photo(sp, pool)
        rows.append(dict(k=k, x=x[k], cf=cf[k], diff=diff[k], y=int(y[k]), t=int(t[k]),
                         region=changed_region(absdiff[k], args.outline_sigma, args.level, args.floor, args.min_area),
                         p_in=float(p_in[k]), p_out=float(p_out[k]), ref=refs[sp]))

    for s in range(len(rows) // 2):          # counterfactuals come in pairs per source diatom
        draw(rows[2 * s:2 * s + 2], push, classes, vmax, os.path.join(args.out_dir, f'{s:03d}.png'),
             labels=args.pair_labels)
    ov = [k for k in args.overview if k < len(rows)]
    draw([rows[k] for k in ov], push, classes, vmax, os.path.join(args.out_dir, 'overview.png'),
         labels=args.pair_labels)
    print(f'{len(rows)} counterfactuals, difference colour scale 0-{vmax:.3f}')
    print(f'saved {args.out_dir}/000.png ... {len(rows) // 2 - 1:03d}.png and overview.png')


if __name__ == '__main__':
    main()
