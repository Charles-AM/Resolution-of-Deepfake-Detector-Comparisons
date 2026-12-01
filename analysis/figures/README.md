# Figure scripts

`fig_resolution.py` draws the resolution map from the fitted coefficients in
`../surface.json` and needs nothing else. Run it from this directory.

`fig_qual.py` reads the ten prediction dumps in `../../results/predictions_v8/`
and renders one clip's twenty crop scores across all ten trained models. It
also expects a face crop image alongside it, named `crop_098_FaceSwap.png`.
That image is **not** redistributed here, because FaceForensics++ frames fall
under the dataset's own access agreement. Extract it yourself from the c40
videos with `src/extract_faces.py`, or drop the panel by deleting the block
that builds `axi`.
