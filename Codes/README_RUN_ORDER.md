# AD cross-species reanalysis v2 – how to run

## 1. Put the code on Google Drive
Upload this whole folder `Codes_v2` to:

`My Drive / Research / Atopic Dermatitis / Research Paper / Codes_v2`

`adv2_utils.py` must sit in the same folder as the notebooks. The notebooks read your knowledge-base files from the folder that already exists:

`Research Paper / Input Data / CTD_Atopic Dermatitis.csv`, `GeneCards_ atopic dermatitis.csv`, `OT_Atopic_Dermatitis.tsv`

All raw data (GEO series matrices, platform annotations, NCBI RNA-seq counts, Ensembl orthologues, PubMed, g:Profiler, Enrichr libraries) are downloaded automatically. You do **not** need to upload any expression files.

## 2. Run the notebooks in Colab, in this order

| Step | Notebook | Approx. time | What you must do |
|---|---|---|---|
| 1 | `NB00_Setup_and_Sample_Curation.ipynb` | 10–20 min | Run all. It stops on purpose. Since v2.1 the reviewed, dataset-specific curation rules are built in, so `MANUAL_OVERRIDES` should normally stay empty. Check the printed "Curation rules changed …" table, set `CONFIRM_SAMPLE_SHEET = True` and run all again. |
| 1b | `NB00b_Array_RMA_from_CEL.ipynb` | 20–40 min | **Only if** NB00 blocks with "array samples have no expression values" (risk: GSE39278). It computes RMA values from the CEL files. Then rerun NB00. |
| 2 | `NB01_Expression_and_DE.ipynb` | 20–40 min | Run all. Check the positive-control table at the end. |
| 3 | `NB02_Meta_Analysis.ipynb` | 2–5 min | Run all. |
| 4 | `NB03_CrossSpecies.ipynb` | 5–15 min | Run all. |
| 5 | `NB04_KnownNovel_and_IPA_Inputs.ipynb` | 10–40 min (PubMed) | Optional: paste an NCBI API key. Run all. |
| 6 | **IPA (by hand)** | – | Follow `Results_v2/NB04/Supplementary_Files/IPA_INSTRUCTIONS.md`. Save the exports in `Results_v2/IPA_exports/`. |
| 7 | `NB05_Pathways.ipynb` | 10–30 min | Run all. Rerun section 6 after adding IPA exports. |
| 8 | `NB06_Replication.ipynb` | 2–5 min | Run all. |
| 9 | `NB07_Figure_Panels.ipynb` | 1 min | Run all. Panel letters: see `Figure_X_panel_guide.txt`. |

## 3. Where results go
Everything is written to `Research Paper/Results_v2/NBxx/{Tables, Figures, Supplementary_Files, Logs, QC}`.
The v1 `Results` folder is never touched.
Each notebook writes `Logs/NBxx_validation_summary.json` (software versions, parameters, run date, checks).

## 4. Figures
* Every single figure: PNG + TIFF (LZW) at **300 DPI**, plus vector **PDF and SVG** (editable text).
* Multi-panel layouts: `Results_v2/NB07/Figures/Figure_<n>_panel.*` (183 mm wide, no letters) + `Figure_<n>_panel_guide.txt`.

## 5. Changing the project location
Only if your Drive path is different: in the first code cell of each notebook, edit `PROJECT_ROOT`.

## 6. Testing status
The code was executed end to end (NB00 → NB07) on **simulated** data that reproduce the GEO, NCBI, Ensembl, PubMed, g:Profiler and Enrichr file formats. This was done in two package environments: pandas 3.0 / numpy 2.5 / scipy 1.18, and pandas 2.2 / numpy 2.1 / scipy 1.14. The core statistics were unit-tested: limma prior recovery, null p-value uniformity, Hedges' g, DerSimonian–Laird, BH, TMM, voom, RRHO2 and Fisher. Real GEO downloads could not be run from the development sandbox, which has no GEO access. The first real run therefore happens in your Colab. Send the `Logs/*.json` files and any error message back for review.

## 7. Version history
* **2.1.0 (16 Oct 2026)** – Dataset-specific sample curation after review of the first real NB00 run: GSE6012, GSE36842, GSE32924, GSE58558, GSE157194, GSE120721, GSE65832, GSE59294 and GSE74136 corrected; patient/animal pairing added for GSE121212, GSE5667, GSE65832 and GSE39278. GSE36842 normals excluded (kit confounded with diagnosis). Contrast `H_ACUTE_LN` replaced by `H_ACUTE_LNL` (acute lesion vs non-lesional, paired). Array series without matrix values are filled from GEO sample tables, or from NB00b (RMA). New checks: no subject with two samples in one group; no included array dataset without values. NB01 refuses a sample sheet made with 2.0.0.
* **2.2.0 (16 Oct 2026)** – Gene keys are harmonised to NCBI GeneIDs for every array, using the official symbol, a unique synonym or LOC<id>. Human and dog NCBI gene_info are used, so the Agilent canine array (GSE58442) and the Affymetrix canine array (GSE74136) now share gene keys in C_MOD. http_get no longer caches HTML/CAPTCHA pages. The human annotation falls back to NCBI gene_info. Affymetrix Gene ST `gene_assignment` is parsed (GSE75890). NB03 stops with an explanation if the cross-species universe is empty. Orthologues are loaded robustly (Ensembl → cache → NCBI).
