# Evaluation Units Matter: Measuring the Resolution of Deepfake-Detector Comparisons

Code, data and results for the paper. This repository holds only what the
paper's numbers come from. The manuscript itself is not here yet. The wider
project, including the c23 campaign, the seen/unseen study, CKA, late fusion,
per-manipulation breakdowns, spectra and the robustness sweeps, stays in the
main repository.

The paper compares a matched pair of detectors, Xception and Xception with a
frequency aware decomposition front end, on FaceForensics++ c40, and asks how
precisely that comparison can be measured. NPR is a supplementary case.

## What is here

```
src/         the 25 modules the paper's analyses import, unmodified
results/     the prediction dumps and analysis outputs behind every number
analysis/    the resolution-map scripts, with their outputs and logs
analysis/figures/   the scripts that draw the paper's two figures
```

## Reproducing each number

Every table and figure traces to a file in `results/`.

**Table 1, split policy.** Means over three training seeds.
`results/in_domain_c40/ablation_table.csv` is the crop randomised arm,
`results/in_domain_c40_vid/ablation_table.csv` the video disjoint arm. Read the
`roc_auc` mean and std columns.

**Figure 1, one clip across ten models.** Built by
`analysis/figures/fig_qual.py` from the ten prediction dumps in
`results/predictions_v8/`. It also needs one FF++ face crop, which is not
redistributed here; see `analysis/figures/README.md`.

**Table 2, rows 1 to 5.** Single seed, fixed split, 2,000 replicates:

```bash
python -m src.cluster_boot \
  --a results/predictions_v8/ffpp_c40_vid_xception_seed0_test.csv \
  --b results/predictions_v8/ffpp_c40_vid_xception_fad_seed0_test.csv \
  --frame-level --margins 0.014 --n-boot 2000 --out-dir out/
```

Drop `--frame-level` for the video aggregated rows. Stored outputs and a
provenance note are in `results/v8_unit_recompute/`.

**Table 2, rows 6 to 8, and Section 4.3.** The crossed bootstrap over
components and runs together, 50,000 replicates. The frozen result is
`results/canonical.json`, which carries the approved wording for the primary
sentence. Conditional variants are tabulated in
`results/analysis/crossed/README.md`.

**Section 4.3, aggregation space.** `results/analysis/agg_space/`. The mean
logit and mean probability rows come from one paired run and must be quoted
together.

**Section 4.4, NPR and the collapsed run.** `results/predictions_npr/` and
`results/predictions_npr2/` are the two campaigns;
`results/analysis/npr/mixture_c1` and `mixture_c2` hold the stratified
subsets.

**Section 4.5 and Figure 2, the resolution map.** `analysis/` holds the
scripts. `calc.py` fits the surface, `transport.py` tests whether coefficients
move between comparisons, `stability.py` runs repeated fits, `cover.py` and
`cover2.py` audit coverage, `nnls_all.py` applies the non negative constraint.
Each has its `.json` or `.log` output beside it.
`analysis/figures/fig_resolution.py` draws the map.

## A provenance warning

`results/analysis/aggregation/` and `results/analysis/cluster_boot/` from the
main repository are **deliberately absent**. Those analyses ran on
`results/predictions/`, the earlier varying-split campaign, where each seed drew
its own split. The paper uses one fixed split throughout, so rows 1 to 5 of
Table 2 were recomputed against `predictions_v8/`.

The two pipelines disagree. On seed 0 the varying-split run gives a paired
difference of −0.0196 and the fixed-split run gives +0.0140. Opposite signs.
Do not mix them.

Prediction dumps from the fixed-split campaigns carry a `split_seed` column.
The older dumps do not. That column is the quickest way to tell them apart.

## Data

The prediction dumps are included, so every analysis in the paper runs without
retraining. The FaceForensics++ videos and the extracted crops are not, since
FF++ requires its own access agreement. `src/extract_faces_v2.py` and
`src/train.py` are here for anyone reproducing from the raw videos. The crops
behind every result were made with

```bash
python -m src.extract_faces_v2 --size 160 --every 12 --max-per-video 20
```

over 150 source-target pairs, giving 30,000 crops. Those are split 80/10/10 by
crop count with no video crossing a split: 24,000 train, 3,000 validation (used
only to select the best checkpoint by ROC-AUC) and 3,000 test.

The test set is 3,000 crops from 150 clips, formed by 30 target videos crossed
with four manipulations and the matching real video, at 20 crops per clip.
Linking each target to its source video collapses those 30 groups into 29
connected components, which is the unit the paper resamples. Following
`src/clusters.py`, these are **source-target components, not verified human
identities**. The split is video disjoint, not identity disjoint: for 28 of the
30 test targets the source video used to build the fakes sits in training. The split manifest
is `results/reference/ffpp_c40_vid_seed0_test_split.json` and the training
configuration is `results/reference/train_args_c40_vid.json`.

## Install

```bash
pip install -r requirements.txt
```

The analysis modules need only numpy and the standard library. torch,
torchvision and tensorboard are needed only to retrain.
