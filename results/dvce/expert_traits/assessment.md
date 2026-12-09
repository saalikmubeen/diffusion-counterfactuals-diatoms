# Expert look-alike counterfactuals vs. the taxonomist's discriminative traits

This is a qualitative visual reading of the sheets in this folder. Each sheet shows one expert pair. Each
row is one counterfactual image towards the look-alike species: original | target species (microscope
image) | counterfactual image | counterfactual explanation (changes outlined). There are 46 counterfactual
images over 9 pairs. CMEN <-> CMED is skipped
because CMED is not in DIATLAS.

**Verdicts:**
- ✓: the trait changes towards the target in most counterfactuals of the pair.
- ~: the trait changes in some counterfactuals only, or only in one direction.
- ✗: the trait does not change visibly.
- n/a: the trait cannot be judged, because the 224-pixel crop cuts it off.

**Caveat:** this reading has not been checked by the taxonomist.

| Pair (n) | Expert trait | What the counterfactuals change | Verdict |
|---|---|---|---|
| ADPY ↔ ADMO (11) | valve shape | ADPY→ADMO (8): every valve becomes linear-elliptic with broadly rounded ends and a darker outline, as in ADMO. ADMO→ADPY (3): the originals are cropped, so the shape cannot be judged. | ✓ |
| | central area of the raphe valve | The transverse central area changes in both directions: it weakens in ADPY→ADMO, and a band appears in 2 of 3 ADMO→ADPY. Most of the edit is on the outline, though. | ~ |
| ADRI ↔ ADSU (4) | valve shape | The edits concentrate at the poles. The apices change, but often as dark artefacts. | ~ |
| | striation (areolae visible in ADSU) | ADRI→ADSU: distinct striae appear on the smooth valve. ADSU→ADRI (3): the striae become fainter and smoother. | ✓ |
| APED ↔ AMID (7) | striation: 2–3 areolae (APED) vs one bar-shaped areola (AMID) | APED→AMID (2): the dotted striae become dark bar-shaped striae on the dorsal side, the clearest match of all pairs. AMID→APED (5): the striae break into rows of dots in 2 of 5; the others mainly change the apices. | ✓ / ~ |
| | valve shape | Valves become more arched (→AMID) or get rounder apices (→APED). | ~ |
| CEUG ↔ CLNT (6) | areola density and shape | In 5 of 6, discrete round dark areolae in a coarse lattice appear over the valve face, as in CLNT. | ✓ |
| DVUL ↔ DEHR (4) | apices (rostrate to capitate in DEHR) | The crop cuts off the apices of these large valves. | n/a |
| | number of costae | Costae become thicker and fewer (→DVUL) or broken into extra segments (→DEHR). Partly consistent, with artefacts. | ~ |
| NCRY ↔ NCPR (1) | stria density, central area | The striae become finer and fainter, like NCRY, and the central area loses contrast. There is only one counterfactual. | ✓ (n=1) |
| | valve shape | The ends are outside the crop. | n/a |
| NGRE ↔ NGER (5) | stria density | NGRE→NGER: the valve becomes broader with coarser, more widely spaced striae. NGER→NGRE: the striae become finer and fainter. | ✓ |
| | shape of the central area | In 2 of 3 NGRE→NGER, an isolated spot appears next to the central area, like the stigma in real NGER. Otherwise the central area hardly changes. | ~ |
| NPAE ↔ NIAR (5) | valve shape and width | NIAR→NPAE: in 2 of 3, the valve becomes broader and lanceolate with tapering ends. NPAE→NIAR (2): the valves become narrower and linear. | ✓ |
| | central fibulae more widely spaced (NPAE) | Not visible. In NIAR→NPAE the fibulae even fade. | ✗ |
| NPAL ↔ NCPL (3) | central constriction (NCPL) | Not visible. The margins stay parallel, and one counterfactual (p = 0.77) has black artefacts at the poles. | ✗ |
| | central fibulae more widely spaced (NCPL) | Not visible. | ✗ |

**Totals over 17 traits:** 7 ✓, 5 ~, 3 ✗, 2 n/a.

**Coarse traits** are reproduced in most pairs. These are valve shape and width, stria density, and
areola shape.

**Fine traits** are not:
- the spacing of the two central fibulae;
- the central constriction;
- apices outside the crop.

These traits are a few pixels wide at 256 × 256 or lie outside the crop. So they are a limit of the image
resolution and preprocessing, and not necessarily of the classifier.
