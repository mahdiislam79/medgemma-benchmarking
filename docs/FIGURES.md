# Figures (level 2: redraw)

Every figure of the paper is in [`../figures/`](../figures/) as the PDF used in the manuscript, with a PNG preview.
The scripts in [`../scripts/figures/`](../scripts/figures/) draw them. They share `fig_common.py` and `figures_style.py`
(one colour per model: MedGemma blue, Gemma 3 orange; sizes for the MIDL text width).

```bash
pip install -r requirements.txt          # pandas, matplotlib, numpy, pillow are enough for the figures
export FIG_OUT=figures_redrawn           # where the PDFs and PNGs are written
python scripts/figures/make_fig_did_heat_v14.py
```

| Paper | File in `figures/` | Script | Reads |
|---|---|---|---|
| Figure 1 | `main/fig1_study_design` | `make_fig1_v18.py` (see note 1) | run folders (`AUDIT_BASE`) and example thumbnails (note 3) |
| Figure 2 | `main/fig2_image_dependence_did` | `make_fig_did_heat_v14.py` | `results/image_first_complete/` |
| Figure 3 | `main/fig3_gap_by_layout` | `make_fig_gap_layout_v7.py` (see note 1) | values typed into the script from the tables named in its docstring; example thumbnails (note 3) |
| Figure 4 | `main/fig4_answer_flips` | `make_fig_flips_bars2_v15.py` | `results/answer_flips_options/table_flips_week11.csv` |
| Figure 5 | `main/fig5_phantom_examples` | `make_fig_phantom_v2.py` | run `qualitative_examples_v1` (`AUDIT_BASE`) |
| Figure 6 | `main/fig6_phantom_sources` | `make_fig_phantom_cases.py` | `results/figure_data/phantom/phantom_carried_vs_new.csv` |
| Figure S1 | `appendix/figS1_item_groups` | `make_fig_did_groups_v7.py` | `analysis_week8/main_figures/*_data.csv` under `AUDIT_BASE` (copies in `results/figure_data/main_figures/`) |
| Figure S2 | `appendix/figS2_information_ladder` | `make_fig_ladder_grid_v15.py` | `results/figure_data/ladder_both_layouts_week10.csv` |
| Figure S3 | `appendix/figS3_abstention_confidence` | `make_fig_noevidence_v7.py` | run folders (`AUDIT_BASE`) |
| Figure S4 | `appendix/figS4_layout_decides_failure` | `make_fig_order_failure_v7.py` | `analysis_week8/phantom_findings_week8.csv` under `AUDIT_BASE` (copy in `results/appendix_analyses/`) and example thumbnails (note 3) |
| Figures S5-S7 | `appendix/figS5_*`, `figS6_*`, `figS7_*` | `notebooks/04_analysis/appendix_analyses.ipynb` | run folders |

**From this repository alone** (no run files): Figures 2, 4, 6 and S2 redraw directly from `results/` (checked before release).
The others read the run folders: set `AUDIT_BASE` to the Drive folder that contains `runs/`.

## Notes

1. **Figures 1 and 3.** The scripts included are the closest versions found; the manuscript files (`fig_design_v10`,
   `fig_gap_layout_v8`) are later revisions of their layout and labels. The numbers are the same as in the derived tables listed in
   [`RESULTS_MAP.md`](RESULTS_MAP.md). *(Release TODO: replace with the final scripts if available.)*
2. **Thumbnails.** Figures 1, 3 and S4 show small dataset images. They are written by the appendix and qualitative notebooks to
   `<AUDIT_BASE>/analysis_week8/qualitative/thumbs/` and are not redistributed here (dataset licenses).
3. Script names keep their version suffix (for example `_v14`) so they match the file names used in the manuscript source.
