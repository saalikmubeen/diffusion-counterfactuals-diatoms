"""Qualitative check of the expert look-alike counterfactuals against the taxonomist's descriptors.

One sheet per expert pair with every counterfactual towards the look-alike (target 1 of each source in
evaluation/vce_pairs_expert.json), zoomed on the specimen:
  original | target species (microscope image from the training set) | counterfactual image |
  counterfactual explanation (changes outlined)
p is the explained classifier's probability for the target species.
The expert's discriminative descriptor of the pair is the sheet's title. Original, counterfactual and
outline share one crop, so shape changes are visible; the target photo is cropped to its own specimen.

  B=DiatlasVCEs/clf_r50madry_random_eps1.0__diff_ft_v2_nativesize/<settings>_s_1
  python diatoms/expert_trait_sheets.py --pth ${B}_wid_0_2_dvces/46.pth ${B}_wid_1_2_dvces/46.pth \
      --summary "APED_AMID:6:+:striae: dots become one bar" "CEUG_CLNT:4:+:areola density and shape" \
      "NGRE_NGER:3:+:stria density" "NPAE_NIAR:3:+:valve width and shape" \
      "DVUL_DEHR:1:-:apices cropped, costae distorted" "NPAL_NCPL:2:-:no central constriction or fibula spacing" \
      --out_dir results/dvce/expert_traits
"""
import argparse
import csv
import os
import sys
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from highlight_changes import changed_region, load_runs, target_photo  # noqa: E402
from recon_metrics import diatom_mask  # noqa: E402
from train_classifier import DATA_NATIVE  # noqa: E402

# discriminative traits given by the taxonomist (CMEN <-> CMED skipped: CMED is not in DIATLAS)
DESCRIPTORS = {
    ('ADPY', 'ADMO'): 'Different valve shape and central area of the raphe valve.',
    ('ADRI', 'ADSU'): 'Different valve shape and striation pattern (areolae visible in ADSU).',
    ('APED', 'AMID'): 'Different valve shape and, above all, a different striation pattern '
                      '(two or three areolae in APED, a single bar-shaped areola in AMID).',
    ('CEUG', 'CLNT'): 'Different striation pattern (density and shape of areolae).',
    ('DVUL', 'DEHR'): 'Valve shape (rostrate to capitate apices in DEHR) + number of costae.',
    ('NCRY', 'NCPR'): 'Valve shape, different striation pattern (density and shape of the central area).',
    ('NGRE', 'NGER'): 'Different striation pattern (density and shape of the central area).',
    ('NPAE', 'NIAR'): 'Valve shape, valve width; the two central fibulae are more widely spaced than the '
                      'others in NPAE.',
    ('NPAL', 'NCPL'): 'General shape (NCPL is slightly constricted in the center whereas NPAL has parallel '
                      'margins); the two central fibulae are more widely spaced than the others in NCPL.',
}

# short versions for the row labels of summary.png
SHORT = {('ADPY', 'ADMO'): 'valve shape, central area', ('ADRI', 'ADSU'): 'valve shape, areolae',
         ('APED', 'AMID'): 'striae: 2-3 areolae vs one bar', ('CEUG', 'CLNT'): 'areola density and shape',
         ('DVUL', 'DEHR'): 'apices, number of costae', ('NCRY', 'NCPR'): 'stria density, central area',
         ('NGRE', 'NGER'): 'stria density, central area', ('NPAE', 'NIAR'): 'valve width, central fibulae',
         ('NPAL', 'NCPL'): 'central constriction, central fibulae'}


def bbox(mask, pad=8):
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return 0, mask.shape[0], 0, mask.shape[1]
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    s = max(h, w) + 2 * pad                      # square crop, so all panels keep the same scale
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(0, cy - s // 2), max(0, cx - s // 2)
    return y0, min(mask.shape[0], y0 + s), x0, min(mask.shape[1], x0 + s)


def crop_photo(img):
    y0, y1, x0, x1 = bbox(diatom_mask(np.repeat(img[..., None] / 255., 3, 2)))
    return img[y0:y1, x0:x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pth', nargs='+', required=True, help='.pth files of the expert-pair run, in order')
    ap.add_argument('--ckpt', default='DiatlasModels/r50madry_random_eps1.0/best.pt', help='for class names')
    ap.add_argument('--summary', nargs='*', default=[],
                    help='rows for summary.png as SHEET:ROW:+ (matches the descriptor) or SHEET:ROW:- (does not), '
                         'optionally :LABEL; ROW is the row number within that pair sheet, e.g. APED_AMID:6:+:valve width')
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    classes = torch.load(args.ckpt, map_location='cpu')['classes']

    x, cf, y, t, p_in, p_out = load_runs(args.pth)
    absdiff = np.abs(cf - x)
    with open(os.path.join(DATA_NATIVE, 'splits_random.csv')) as f:
        pool = {}
        for r in csv.DictReader(f):
            if r['split_random'] == 'train' and r['species_code']:
                pool.setdefault(r['species_code'], []).append(r['path'])

    def draw(ks, out, title=None, labels=None):
        n = len(ks)
        fig, ax = plt.subplots(n, 4, figsize=(4 * 2.1, n * 2.25 + (0.6 if title else 0)), squeeze=False)
        for r, k in enumerate(ks):
            src, tgt = classes[y[k]], classes[t[k]]
            m = diatom_mask(np.repeat(x[k][..., None], 3, 2)) | diatom_mask(np.repeat(cf[k][..., None], 3, 2))
            y0, y1, x0, x1 = bbox(m)
            region = changed_region(absdiff[k], 4, 0.5, 0.03, 60)[y0:y1, x0:x1]
            panels = [(x[k][y0:y1, x0:x1], 1, f'original ({src})'),
                      (crop_photo(target_photo(tgt, pool)), 255, f'target species {tgt}\n(microscope image)'),
                      (cf[k][y0:y1, x0:x1], 1, f'counterfactual image\np({tgt}) {p_in[k]:.2f} -> {p_out[k]:.2f}'),
                      (cf[k][y0:y1, x0:x1], 1, 'counterfactual explanation\n(changes outlined)')]
            for c, (img, vmax, ttl) in enumerate(panels):
                ax[r, c].imshow(img, cmap='gray', vmin=0, vmax=vmax)
                ax[r, c].set_title(ttl, fontsize=8)
                ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
                for sp in ax[r, c].spines.values():
                    sp.set_visible(False)
            if labels:
                text, color = labels[r]
                ax[r, 0].set_ylabel(text, fontsize=8.5, color=color)
            if region.any():
                ax[r, 3].contourf(region, levels=[0.5, 1.5], colors=['red'], alpha=0.18)
                ax[r, 3].contour(region, levels=[0.5], colors=['red'], linewidths=1)
        top = 1
        if title:
            top = 1 - 0.6 / (n * 2.25 + 0.6)          # 0.6 inch for the title
            fig.suptitle(title, fontsize=9.5, y=1 - (1 - top) / 6, va='top')
        fig.tight_layout(rect=(0, 0, 1, top))
        fig.savefig(out, dpi=120)
        plt.close(fig)

    sheets = {}
    for (a, b), desc in DESCRIPTORS.items():
        ks = [k for k in range(0, len(t), 2) if {classes[y[k]], classes[t[k]]} == {a, b}]  # look-alike rows
        ks.sort(key=lambda k: (classes[y[k]], k))
        if not ks:
            continue
        sheets[f'{a}_{b}'] = ks
        out = os.path.join(args.out_dir, f'{a}_{b}.png')
        draw(ks, out, title=f'{a} <-> {b}: ' + '\n'.join(textwrap.wrap(desc, 95)))
        print(f'{a}<->{b}: {len(ks)} counterfactuals -> {out}')

    if args.summary:
        ks, labels = [], []
        for item in args.summary:
            sheet, row, verdict, *text = item.split(':', 3)
            ks.append(sheets[sheet][int(row) - 1])
            trait = '\n'.join(textwrap.wrap(text[0] if text else SHORT[tuple(sheet.split('_'))], 24))
            labels.append(('\u2713 matches\n' + trait, 'tab:green') if verdict == '+'
                          else ('\u2717 does not match\n' + trait, 'tab:red'))
        draw(ks, os.path.join(args.out_dir, 'summary.png'), labels=labels)
        print(f'summary: {len(ks)} rows -> {args.out_dir}/summary.png')

if __name__ == '__main__':
    main()
