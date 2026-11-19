# Paper figures

Built from the recorded runs folder only (read-only). Each script writes PDF + PNG, and `make_figures.py` also writes a `*_data.csv` with every plotted number.

```
python figures/make_design.py   figures/out
python figures/make_figures.py  <runs_dir> figures/out
python figures/make_examples.py <runs_dir> figures/out [SLAKE test.json] [SLAKE imgs dir]
```

Style: `style.py` — Latin Modern Roman 8 pt cut (matches the paper body font), every figure drawn at the 6.0 in MIDL text width so it is included at `width=\linewidth` without scaling; MedGemma blue #2a78d6, Gemma 3 orange #eb6834 in every figure; palette checked for colour-vision deficiency).
`fig_design` uses a synthetic Shepp-Logan phantom, so it contains no dataset images.
`fig_examples` shows placeholders until SLAKE test.json and the image folder are passed; check each image's licence before publishing.
