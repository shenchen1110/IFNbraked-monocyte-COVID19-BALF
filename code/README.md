# IFN-braked monocyte state in COVID-19 BALF — analysis code

Reproducible code for the manuscript (Journal of Inflammation Research submission).

## Data
Download GSE145926 from GEO:
  wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE145nnn/GSE145926/suppl/GSE145926_RAW.tar
  tar -xf GSE145926_RAW.tar

## Run
  pip install -r requirements.txt
  python analysis_pipeline.py ./GSE145926_RAW ./results

## Notes
- Each sample is subsampled to <=2500 cells (memory-friendly); remove the subsample step for full-data runs.
- Marker matrix (Table S1), differential expression (Table S2), enrichment (Table S3),
  per-donor decomposition (Table S4), pseudotime correlations (Table S5), ligand-receptor
  scores (Tables S6-S7), PAGA connectivity (Table S8), and neighbor purity (Table S9)
  are included as additional data files with the submission package.
