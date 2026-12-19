# Spatial mapping of macrophage lipid handling at fibrotic niches in the right ventricle during chronic hypobaric hypoxia: a public-data spatial study and single-centre validation protocol

Where do myeloid cells with high lipid-handling scores sit in the right ventricle? This study measures their proximity to activated fibroblasts and matrix-rich tissue, then asks how much information neighbouring cells carry about the lipid state of a focal cell.

![Lipid scores inside and outside fibrotic niches, distance to fibroblasts, and correlations with nearby cell populations](evidence/observed/niches.png)

*Read the panels from left to right.* The first compares mean lipid scores inside and outside each niche. The second shows distance to the nearest fibroblast. The third relates lipid scores to local cell composition and gene expression. Each panel uses the human right ventricular Xenium atlas.

## From a tissue section to a neighbourhood

**568,651 cells · 477 genes · 9 sections**

The atlas spans non-failing right ventricles (NF), compensated pressure overload (pRV) and right ventricular failure (RVF), with three sections per stage. Six capture regions contain these nine sections. All neighbour searches stay within a section.

The spatial analysis follows 47,144 myeloid cells. Each cell's lipid score combines *LPL*, *CD36*, *PPARG*, *PLIN4* and *TREM2*. Counts are scaled to 100 per cell and transformed with `log1p`. The five-gene mean is standardised across the full atlas.

| Spatial scale | Measurement |
| --- | --- |
| One myeloid cell | Lipid score and membership in its section's upper quartile |
| 15 nearest cells | Cell classes, matrix expression and hypoxia signals for the graph model |
| 30 nearest cells | Activated fibroblast fraction and mean matrix score for the two niche definitions |
| One held-out section | Evaluation on a donor excluded from model fitting |

[Myeloid profiles](evidence/observed/myeloid.png) · [Section-level model comparisons](evidence/observed/folds.png)

## The tissue comparisons

Six bulk series contribute 198 samples. The two human cohorts address disease stage and heart failure. The animal studies separate ventricular compartment, exposure and macrophage origin. Each series retains its own expression scale and reference groups.

| GEO series | Material | Selected observations |
| --- | --- | --- |
| GSE345643 | Human right ventricle, Xenium | 3 NF, 3 pRV and 3 RVF sections |
| GSE345645 | Human right ventricle, gene counts | 29 NF, 78 pRV and 35 RVF |
| GSE120852 | Human right ventricle, FPKM | 5 per group across NF, left heart failure and biventricular failure |
| GSE245300 | Rat left ventricle | 6 normoxia and 6 high altitude |
| GSE186989 | Rat heart | 4 controls and 4 Sugen/hypoxia |
| GSE133402 | Rat ventricular pairs | 3 normoxia and 3 hypoxia in each ventricle |
| GSE283567 | Mouse lung interstitial macrophages | 3 wild-type samples each at baseline, day 4 and day 14 |

The [source list](dataset_urls.txt) pairs GEO downloads with the [file catalogue](evidence/geo_files.json). The clinical arm describes a planned retrospective analysis of a separate single-centre cohort. The public analyses use the seven series above.

## Recreate the figures

Run the following commands from the project root in a Python 3.14 environment.

```bash
python -m pip install -r code/requirements.txt
export PYTHONPATH=code
python -m rv_niches.study download --verify-captures
python -m rv_niches.study all --verify-captures
```

The capture review compares six regional matrices and annotation tables against the merged atlas. Omit `--verify-captures` from both commands to use only the seven main assays and their sample tables. To work on one part of the study, select `--scope bulk` or `--scope spatial` when downloading.

**Bulk expression** runs with `python -m rv_niches.study bulk`. The output records sample selection, gene coverage, programme scores and group contrasts in `results/bulk.json`.

**Spatial analysis** runs in four stages. Use `prepare`, `niches`, `train` and `figures` in that order with `python -m rv_niches.study`. The graph model trains for 18 epochs per donor split. All six models share the same held-out sections. The [model results](evidence/observed/models.json) include AUROC, precision–recall performance, Brier scores and attention by cell class.

Source files live in `geo`, working arrays and training state in `scratch`, and tables and figures in `results`. The options `--data`, `--work` and `--output` change those locations. Use `train --resume` to continue an interrupted fit with the same data and settings.
