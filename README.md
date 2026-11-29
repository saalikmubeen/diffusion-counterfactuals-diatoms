# Diffusion Visual Counterfactual Explanations: Reproduction and Extension

**CS8813 course project** by Omar Tkito and Saalik Mubeen.

We reproduce **Diffusion Visual Counterfactual Explanations (DVCE)**
([Augustin et al., NeurIPS 2022](https://arxiv.org/abs/2210.11841)) on ImageNet and extend its evaluation:
- independent classifiers;
- classifier gradients;
- a qualitative check on diatoms (microscopic algae) against a taxonomist's descriptions of the traits that
  separate look-alike species.

A visual counterfactual explanation is a minimally changed, realistic image that the classifier assigns to
a different class. DVCE generates it with a diffusion model. An adversarially robust classifier guides the
generation, and an L1 distance term keeps the image close to the original.

This repository builds on the authors' code ([valentyn1boreiko/DVCEs](https://github.com/valentyn1boreiko/DVCEs);
their README: [README_DVCE_original.md](README_DVCE_original.md)).

## Hypotheses

- **H1 (replication):** with the authors' code and parameters, DVCE produces counterfactuals on ImageNet
  that reach the target class, stay close to the original and remain realistic, as reported in the paper.
- **H2 (independent validity):** classifiers that were not used during generation also recognise the
  counterfactual as the target class.
- **H3 (transfer to a scientific domain):** on diatoms, DVCE changes the diatom itself, and the changes
  resemble differences between real species.
- **H4 (classifier gradients):** the gradient of a robust classifier concentrates on the object.

All runs use the authors' default parameters:
- 200 diffusion steps, starting at step 100;
- C_c = 0.1 and C_d = 0.15 with the L1 distance;
- the robust Madry + FT ResNet-50 as the explained classifier, so no cone projection is needed.

## Results

### Replication on ImageNet (32 images)

| Method | Source | L1 ↓ | L1.5 ↓ | L2 ↓ | LPIPS ↓ | Target confidence ↑ |
|---|---|---|---|---|---|---|
| DVCE | Paper | 12799 | 293 | 48 | 0.35 | 0.932 |
| | Ours | 13243 | 300 | 49 | 0.40 | 0.995 |
| SVCE | Paper | 5139 | 139 | 26 | 0.20 | 0.945 |
| | Ours | 5109 | 136 | 25 | 0.25 | 0.989 |
| Blended Diffusion | Paper | 35678 | 722 | 108 | 0.58 | 0.825 |
| | Ours | 19324 | 410 | 63 | 0.41 | 0.596 |

- **Main trends reproduced:** SVCE makes the smallest changes, and DVCE reaches high confidence with larger
  changes.
- **Blended Diffusion:** its counterfactuals are closer to the original than in the paper, but its target
  confidence is much lower.
- **Visual quality varies:** some counterfactuals are convincing, others are not (see below).

| | Successful | Partial | Unsuccessful |
|---|---|---|---|
| Original | <img src="results/course_imagenet/retriever_original.png" width="160"> | <img src="results/course_imagenet/cheetah_original.png" width="160"> | <img src="results/course_imagenet/hartebeest_original.png" width="160"> |
| Counterfactual | <img src="results/course_imagenet/retriever_generated.png" width="160"> | <img src="results/course_imagenet/leopard_generated.png" width="160"> | <img src="results/course_imagenet/bison_generated.png" width="160"> |
| | Chesapeake Bay retriever → Labrador retriever | cheetah → leopard | hartebeest → bison |

### Gradient analysis (ImageNet)

| Retriever | Cheetah | Hartebeest |
|---|---|---|
| <img src="results/course_imagenet/retriever_gradient.png" width="160"> | <img src="results/course_imagenet/cheetah_gradient.png" width="160"> | <img src="results/course_imagenet/hartebeest_gradient.png" width="160"> |

The accumulated classifier gradients concentrate on relevant parts of the animal (legs, ears, horns, nose,
eyes, and the coat of the cheetah). This also holds when the counterfactual is not convincing. We did not
compare with a non-robust classifier.

### Independent classifiers (ImageNet)

![Independent classifiers](results/course_imagenet/independent_classifiers.png)

The plot shows the mean target confidence during generation for 32 images, with two classifiers that DVCE
did not use. At the end of generation:

| Classifier | Target confidence |
|---|---|
| Guiding classifier | about 99% |
| Standard ResNet-50 (not used by DVCE) | about 97% |
| EfficientNet-B7 (not used by DVCE) | about 77% |

### Diatoms: do the changes match a taxonomist's traits?

A taxonomist described the traits that separate pairs of look-alike diatom species from the DIATLAS
dataset. We generated 46 counterfactuals for 9 of these pairs. We then compared each one with a real photo
of the target species and with an outline of the regions that changed most.

![Expert-trait examples](results/dvce/expert_traits/summary.png)

*Columns: original; real photo of the target species; counterfactual with the classifier's target
probability before → after; changed regions outlined in red. Green labels: the change matches the
taxonomist's trait. Red labels: it does not, although the classifier is convinced.*

| 17 traits in 9 pairs | |
|---|---|
| Reproduced in most counterfactuals | 7 |
| Partly reproduced | 5 |
| Not visible | 3 |
| Cannot be judged (outside the image crop) | 2 |

- **Reproduced:** larger structures such as valve shape and width, stria density and areola shape.
- **Not reproduced:** fine traits such as the spacing of the central fibulae and a slight central
  constriction.

A high target confidence therefore does not guarantee a biologically meaningful change. This is our own
reading and has not been validated by the taxonomist. The per-pair table is in
[results/dvce/expert_traits/assessment.md](results/dvce/expert_traits/assessment.md).

## Installation

```bash
conda env create -f python_38_dvces.yml
conda activate python_38_dvces
```

The code needs Python 3.8, PyTorch 1.9 and CUDA 11.1. Notes for RTX 3090 GPUs are in [env.md](env.md).

## Data and checkpoints

Data and checkpoints are not in the repository because of their size.

| Resource | Source | Location |
|---|---|---|
| ImageNet validation set | [image-net.org](https://image-net.org) | `--data_folder` |
| DIATLAS dataset | [Zenodo 16260887](https://zenodo.org/records/16260887) | `--root` |
| OpenAI 256×256 diffusion model, robust ImageNet ResNet-50 (Madry + FT) | links in [README_DVCE_original.md](README_DVCE_original.md) | `checkpoints/`, `ImageNet1000Models/` |
| Diatom diffusion model and robust diatom classifier | trained with steps 2 and 3 below | `checkpoints/diatlas/`, `DiatlasModels/` |

## How to run

### ImageNet replication

These are the authors' commands with their default configuration:

```bash
python imagenet_VCEs.py --data_folder $data_folder --num_imgs 32 --denoise_dist_input       # DVCE
python imagenet_VCEs.py --data_folder $data_folder --num_imgs 32 --config 'svce.yml'        # SVCE
python imagenet_VCEs.py --data_folder $data_folder --num_imgs 32 --config 'blended.yml' \
    --use_blended --background_preservation_loss                                            # Blended Diffusion
```

### Diatoms

For the diatom experiment, the diffusion model is fine-tuned on diatom images and a robust ResNet-50 is
adversarially fine-tuned on 759 species.

**1. Preprocess DIATLAS** (the second script reuses the split made by the first)
```bash
python diatoms/prepare_diatlas.py --root /path/to/diatlas
python diatoms/prepare_diatlas_nativesize.py --root /path/to/diatlas
```

**2. Fine-tune the diffusion model** (2 GPUs, about 19 h)
```bash
GPUS=0,1 RUN=ft_v2_nativesize bash diatoms/train_diffusion.sh --total_steps 30000 \
    --data_root data/diatlas_nativesize_crop224_canvas256
```

**3. Train the robust classifier** (1 GPU, about 2 h)
```bash
python diatoms/train_classifier.py --run r50madry_random_eps1.0 --split_mode random \
    --init madry_r50 --eps 1.0 --augment strong --epochs 20
```

**4. Generate counterfactuals for the look-alike pairs**
```bash
python diatoms/select_pairs_expert.py --out evaluation/vce_pairs_expert.json
NAME=expert_pairs PAIRS=evaluation/vce_pairs_expert.json bash diatoms/run_dvce_experiment.sh
```

**5. Make the comparison figures**
```bash
python diatoms/highlight_changes.py --pth <run>.pth --out_dir results/dvce/highlight/expert_pairs
python diatoms/expert_trait_sheets.py --pth <run>.pth --out_dir results/dvce/expert_traits
```

The exact commands and run paths are in [diatoms/COMMANDS.md](diatoms/COMMANDS.md), sections 27–29.

## Limitations

- **Small evaluation:** 32 ImageNet images, and FID is not reproduced.
- **Gradient analysis:** three examples, with no non-robust comparison.
- **Diatom resolution and cropping:** 256 × 256 images and cropping may hide fine traits.
- **No expert validation:** the diatom assessment has not been validated by the taxonomist.
