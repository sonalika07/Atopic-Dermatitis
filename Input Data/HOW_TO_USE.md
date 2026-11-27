# How to Run MetaDE — Atopic Dermatitis Study

## Files in this folder

| File | What it is |
|------|------------|
| `run_MetaDE.R` | Complete R script — run this |
| `Canine_AD_Normal_pvalue_matrix.csv` | p-values, 303 genes × 6 canine datasets |
| `Canine_AD_Normal_log2FC_matrix.csv` | log2FC values, same structure |
| `Human_LN_pvalue_matrix.csv` | p-values, 3493 genes × 5 human L_N datasets |
| `Human_LN_log2FC_matrix.csv` | log2FC values, same structure |
| `Human_NLN_pvalue_matrix.csv` | p-values, 531 genes × 2 human NL_N datasets |
| `Human_NLN_log2FC_matrix.csv` | log2FC values, same structure |
| `Human_LNL_pvalue_matrix.csv` | p-values, 371 genes × 1 dataset (GSE6012 only) |
| `Human_LNL_log2FC_matrix.csv` | log2FC values, same structure |

**Matrix format:** rows = gene symbols, columns = dataset names, `NA` = gene not detected in that dataset.

---

## Option A — Run in RStudio (recommended, easiest)

1. Open RStudio.
2. Copy all files from this folder into one local directory (e.g., `C:/MetaDE_Analysis/`).
3. Set that as your working directory: `setwd("C:/MetaDE_Analysis/")`
4. Open `run_MetaDE.R` and click **Source** (top-right of the script pane).
5. MetaDE will auto-install on first run.
6. Results are written to a `MetaDE_Output/` subfolder.

**Expected run time:** ~5–15 minutes for the human L_N dataset (868 genes, 500 permutations). Canine takes about 1–2 minutes.

---

## Option B — Run in Google Colab (R kernel)

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Create a new notebook.
3. Change the runtime to **R**: Runtime → Change runtime type → R.
4. Upload all CSV files using the Files panel (folder icon on the left).
5. Paste and run the full `run_MetaDE.R` script in a code cell.
6. Download the `MetaDE_Output/` results files when done.

---

## Option C — Command line / terminal

```bash
cd /path/to/your/folder/
Rscript run_MetaDE.R
```

---

## Understanding the output columns

| Column | Meaning |
|--------|---------|
| `Gene_Symbol` | HGNC gene symbol |
| `Datasets_Count` | Number of datasets where this gene appeared |
| `Median_log2FC` | Median log2 fold change across datasets |
| `Direction` | Majority direction: Up or Down |
| `Direction_Consistent` | TRUE if all datasets agree on direction |
| `N_Up / N_Down` | Number of datasets showing up/down regulation |
| `AW_pval` | AW-Fisher combined p-value (permutation-calibrated) |
| `AW_FDR` | BH-corrected AW p-value — **use this for significance** |
| `Fisher_pval / Fisher_FDR` | Fisher's χ² combination (comparison) |
| `Stouffer_pval / Stouffer_FDR` | Stouffer's Z combination (comparison) |
| `pi_value` | `\|Median log2FC\| × −log10(AW_FDR)` — used for ranking |
| `Significant_AW` | TRUE if AW_FDR < 0.05 |

---

## What makes AW-Fisher different from plain Fisher?

Plain Fisher gives each study equal weight and combines all of them. AW-Fisher (Adaptively Weighted) tests every possible subset of studies for each gene and picks the subset that gives the strongest signal. This means:

- A gene significant in 3 out of 6 datasets is not penalised by the 3 noisy datasets.
- A gene consistent across all 6 datasets gets full credit.
- P-values are calibrated by permutation so they are properly controlled.

For your study, this matters because your canine datasets differ in study design (natural AD vs IgE-challenge models) and sample size (6 to 160 genes), so adaptive weighting is more appropriate than treating all datasets equally.

---

## Important notes

1. **`nperm = 500`** in the script is a reasonable default. For the final publication version, change it to `nperm = 1000` for more accurate p-value calibration. Higher permutations = slower but more precise.

2. **Human NL_N has only 2 datasets** (Sheet18 and GSE6012), so the meta-analysis result is minimal (only 4 genes overlap). This is a known limitation — more NL_N datasets would improve this.

3. **Human L_NL has only 1 dataset** (GSE6012) — no meta-analysis is possible. The script passes it through with BH-corrected individual p-values.

4. **AW method may fall back to Fisher** if there is an error (e.g., R version compatibility). The Fisher result is still valid and publishable.

5. **Genes with NA in all columns** for a given dataset were not detected in that dataset. This is expected — each DEG list covers different subsets of the transcriptome.

---

## What to do with the results

After running MetaDE, the next step in the analysis is:

1. Take all `Significant_AW == TRUE` genes from each comparison.
2. Remove any remaining LOC, MT-, XLOC genes (already pre-filtered in input files).
3. Run database classification: CTD → DisGeNET → Open Targets → GeneCards → PubMed.
4. Apply pathway-plausibility filter to classify "previously underreported" associations.
5. Cross-species ortholog mapping using pybiomart.
6. Functional enrichment analysis per gene category.
