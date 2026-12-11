# Figure scripts

Run each from this directory.

`fig_resolution_lines.py` draws the resolution map as one curve per training
run count, with the target half width and the completed design marked. It needs
nothing but its own coefficients.

`fig_resolution.py` is the earlier contour version of the same surface. Kept
because it shows the whole plane rather than slices through it.

`fig_qual.py` reads the ten prediction dumps in `../../results/predictions_v8/`
and renders one clip's twenty crop scores across all ten trained models. It
also expects a face crop image alongside it, named `crop_098_FaceSwap.png`.
That image is **not** redistributed here, because FaceForensics++ frames fall
under the dataset's own access agreement. Extract it yourself from the c40
videos with `src/extract_faces_v2.py`, or drop the panel by deleting the block
that builds `axi`.
