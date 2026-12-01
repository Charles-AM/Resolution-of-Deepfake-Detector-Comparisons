# V8 fixed-split unit bootstrap (recomputed)

Rows 1-5 of the paper's Table 2 come from these files, NOT from
`results/analysis/aggregation/` or `results/analysis/cluster_boot/`.

Those committed analyses were run on `results/predictions/` (the varying-split
campaign, no `split_seed` column). The paper states one fixed split throughout,
so they could not be used.

Recomputed with the repo's own unmodified module against the fixed-split dumps:

    python -m src.cluster_boot \
      --a results/predictions_v8/ffpp_c40_vid_xception_seed<N>[_split0]_test.csv \
      --b results/predictions_v8/ffpp_c40_vid_xception_fad_seed<N>[_split0]_test.csv \
      [--frame-level] --margins 0.014 --n-boot 2000

Per-seed frame-pooled differences reproduce the known V8 values exactly:
+0.0140, -0.0127, -0.0201, +0.0045, -0.0152.

Cross-check: contribution-2-evidence.md lines 118-123 records varying-split
seed 0 = -0.0196 and V8 seed 0 = +0.0140. The sign differs between pipelines.
