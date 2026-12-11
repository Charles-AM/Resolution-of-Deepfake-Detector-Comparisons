# Resolution of Deepfake-Detector Comparisons

Code, data and results for a study of how evaluation choices change what a
detector comparison can establish. The write-up is not here.

Everything compares Xception against Xception with a frequency-aware
decomposition front end, on FaceForensics++ at c40. NPR is a supplementary
case.

## The experiments

**Split policy.** Three architectures, ResNet-18, Xception and Xception + FAD,
under two split policies: test crops drawn at random from the pool, and splits
where no video crosses the boundary. Three seeds each.
`results/in_domain_c40/` is the crop-randomised arm, `results/in_domain_c40_vid/`
the video-disjoint one.

**Reporting choices on one fixed split.** The same predictions analysed eight
ways, varying how frame scores are pooled into video scores and what unit the
bootstrap resamples. `results/predictions_v8/`, `results/v8_unit_recompute/`.

**The primary comparison.** A crossed bootstrap resampling 29 source-target
components and 5 training runs together, with the two conditional variants that
hold one factor fixed. `results/canonical.json`, `results/analysis/crossed/`.

**Aggregation space.** Averaging frame scores in logit space against
probability space. `results/analysis/agg_space/`.

**NPR, supplementary.** The same comparison executed twice. One seed collapsed
to a constant output in each campaign. `results/predictions_npr/`,
`results/predictions_npr2/`, `results/analysis/npr/`.

**The resolution map.** A surface fitted to subsampled designs and then stress
tested: repeated fits, transfer between comparisons and between executions,
coverage, and inversion near its run boundary. `analysis/`, with a `.json` or
`.log` beside each script.

Figure scripts are in `analysis/figures/`.

## Data

The prediction dumps are included, so every analysis runs without retraining.
The FaceForensics++ videos and the extracted crops are not, since FF++ has its
own access agreement. The crops were made with

```bash
python -m src.extract_faces_v2 --size 160 --every 12 --max-per-video 20
```

over 150 source-target pairs, giving 30,000 crops split 80/10/10 by crop count
with no video crossing a split: 24,000 train, 3,000 validation, 3,000 test. The
test set is 150 clips from 30 target videos, which collapse into 29 connected
components once each target is linked to its source. Following
`src/clusters.py`, those are **source-target components, not verified human
identities**: the split is video-disjoint rather than identity-disjoint, and for
28 of the 30 test targets the source video sits in training.

## One warning

`results/predictions/` from the main repository is deliberately absent. It is
the earlier varying-split campaign, where each seed drew its own split. On seed
0 it gives a paired difference of −0.0196 where the fixed-split run gives
+0.0140. Opposite signs, so do not mix them. Fixed-split dumps carry a
`split_seed` column and the older ones do not, which is the quickest way to tell
them apart.

## Install

```bash
pip install -r requirements.txt
```

The analysis modules need only numpy and the standard library. torch and
torchvision are needed only to retrain.
