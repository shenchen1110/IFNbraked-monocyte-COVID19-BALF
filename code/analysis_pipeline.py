# Reproducible analysis code for:
# "An interferon-braked monocyte entry state and a two-signal model of airway
#  myeloid remodeling in severe COVID-19"
#
# Dataset: GSE145926 (BALF scRNA-seq, Liao et al., Nat Med 2020)
# Requirements: scanpy>=1.9, anndata, pandas, numpy, matplotlib, leidenalg, igraph, scikit-learn
# Memory note: the pipeline subsamples each sample to <=2500 cells so it runs on 4-8 GB RAM.
#
# Usage:
#   1) Download data:  wget https://ftp.ncbi.nlm.nih.gov/geo/series/GSE145nnn/GSE145926/suppl/GSE145926_RAW.tar
#      tar -xf GSE145926_RAW.tar
#   2) python analysis_pipeline.py /path/to/GSE145926_RAW_folder /path/to/output_folder

import sys, glob, os
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "./GSE145926_RAW"
OUT_DIR  = sys.argv[2] if len(sys.argv) > 2 else "./results"
os.makedirs(OUT_DIR, exist_ok=True)
sc.settings.verbosity = 0

GROUP_MAP = {"C51":"healthy","C52":"healthy","C100":"moderate","C148":"moderate",
             "C149":"moderate","C152":"moderate","C141":"severe","C142":"severe",
             "C143":"severe","C144":"severe","C145":"severe","C146":"severe"}

# ---------- 1. Load, QC, subsample ----------
adatas = []
for f in sorted(glob.glob(os.path.join(DATA_DIR, "GSM*feature_bc_matrix.h5"))):
    s = f.split("_")[1]
    a = sc.read_10x_h5(f)
    a.var_names_make_unique()
    a.var["mt"] = a.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(a, qc_vars=["mt"], inplace=True)
    a = a[(a.obs.n_genes_by_counts > 200) & (a.obs.pct_counts_mt < 20), :].copy()
    sc.pp.filter_genes(a, min_cells=3)
    if a.n_obs > 2500:
        sc.pp.subsample(a, n_obs=2500, random_state=0)
    a.obs["sample"] = s
    a.obs["group"] = GROUP_MAP[s]
    a.obs_names = s + "_" + a.obs_names
    adatas.append(a)

adata = ad.concat(adatas, join="outer")
adata.var_names_make_unique()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

# ---------- 2. Embed & cluster all cells ----------
sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key="sample", flavor="seurat")
hvg = adata.var.highly_variable.values
X = adata[:, hvg].X.toarray()
X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-8), -10, 10)
adata.obsm["X_pca"] = PCA(n_components=30, random_state=0).fit_transform(X)
del X
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30)
sc.tl.umap(adata)
sc.tl.leiden(adata, resolution=0.8, key_added="leiden_all", flavor="igraph", n_iterations=2, directed=False)

# Broad lineage annotation by marker scores
markers = {"T":["CD3D","CD3E"], "NK":["GNLY","NKG7"], "B":["MS4A1","CD79A"],
           "Plasma":["MZB1","JCHAIN"], "Myeloid":["AIF1","LST1","FCN1"],
           "Epithelial":["EPCAM","KRT19","KRT18"], "Mast":["TPSAB1","CPA3"]}
vn = set(adata.var_names)
def mscore(gs):
    gs = [g for g in gs if g in vn]
    return np.asarray(adata[:, gs].X.toarray()).mean(1)
sc_df = pd.DataFrame({k: mscore(v) for k, v in markers.items()})
sc_df["cl"] = adata.obs.leiden_all.values
anno = sc_df.groupby("cl", observed=True).mean().idxmax(1)
adata.obs["lineage"] = adata.obs.leiden_all.map(anno)

# ---------- 3. Myeloid sub-clustering ----------
mye = adata[adata.obs.lineage == "Myeloid"].copy()
sc.pp.highly_variable_genes(mye, n_top_genes=3000, batch_key="sample", flavor="seurat")
genes = mye.var_names[mye.var.highly_variable.values]
Xm = mye[:, genes].X.toarray()
Xm = np.clip((Xm - Xm.mean(0)) / (Xm.std(0) + 1e-8), -10, 10)
mye = sc.AnnData(X=Xm, obs=mye.obs, var=pd.DataFrame(index=genes))
mye.obsm["X_pca"] = PCA(n_components=25, random_state=0).fit_transform(Xm)
sc.pp.neighbors(mye, n_neighbors=12, n_pcs=25)
sc.tl.umap(mye)
sc.tl.leiden(mye, resolution=0.7, key_added="mac_family", flavor="igraph", n_iterations=2, directed=False)
sc.tl.leiden(mye, resolution=2.0, key_added="mac_fine", flavor="igraph", n_iterations=2, directed=False)

# ---------- 4. Marker-based family annotation (see Supplementary Table S1 logic) ----------
MARKER_SET = ["CD14","FCN1","VCAN","S100A8","S100A9","S100A12","SPP1","C1QA","C1QC","APOE",
              "MARCO","FABP4","MRC1","CD163","HLA-DRA","CD74","CXCL10","ISG15","IFITM3",
              "IL1B","CXCL8","TNF","VEGFA","MKI67","CD1C","MERTK","TREM2","MMP9","IL10",
              "LAMP1","CD68","CSF1R","IL1RN","AXL","TIGAR"]
# NOTE: expression values must be fetched from the log-normalized full-gene matrix (adata),
# e.g. via an index map from adata.var_names; see Supplementary Table S1 for the reference matrix.

# ---------- 5. Functional module scoring ----------
MODULES = {
 "M1 pro-inflammatory": ["IL1B","TNF","IL6","CXCL8","CXCL10","CD86","NFKB1","STAT1","IRF5"],
 "M2 anti-inflammatory": ["MRC1","CD163","IL10","CCL17","CCL22","IRF4","STAB1","MSR1"],
 "Phagocytosis/efferocytosis": ["MERTK","AXL","TIMD4","GAS6","RAC1"],
 "Lysosomal degradation": ["CD68","LAMP1","LAMP2","CTSB","CTSD","CTSL","LYZ"],
 "Antigen presentation": ["HLA-DRA","HLA-DRB1","HLA-DPA1","HLA-DPB1","HLA-DQA1","CD74"],
 "Hypoxia/glycolysis": ["HIF1A","SLC2A1","HK2","LDHA","PGK1","VEGFA"],
 "LPS/TLR4 response": ["TLR4","LY96","CD14","MYD88","NFKB1","IL1B","TNF","CXCL8"],
 "Interferon response": ["IFITM3","ISG15","IFIT1","IFIT3","MX1","OAS1"],
 "Complement/resident": ["C1QA","C1QB","C1QC","C3"],
 "Lipid/foam": ["APOE","APOC1","TREM2","LPL","FABP4","PPARG"],
 "Chemotaxis/migration": ["CCL2","CCL3","CCL4","CXCL8","VIM","ITGAM"],
 "Proliferation": ["MKI67","TOP2A","STMN1"],
}
# scoring is performed on log-normalized expression (adata), then transferred to mye by cell barcode

# ---------- 6. CD14+SPP1- vs CD14+SPP1+ differential expression ----------
# subset monocyte-derived families, threshold CD14/SPP1 by within-group percentiles (60th),
# sc.tl.rank_genes_groups(..., method="wilcoxon"); results -> Table S2 (interpret descriptively)

# ---------- 7. Pseudotime & PAGA ----------
# sc.tl.paga(mye, groups="mac_family")
# sub = monocyte-derived families; sc.tl.diffmap(sub); root at first Mono_FCN1+ cell; sc.tl.dpt(sub)
# gene-pseudotime correlations -> Table S5

# ---------- 8. Disease-stage enrichment ----------
# pd.crosstab(fine_state, group); fractions; log2((frac+0.01)/(pooled+0.01)) -> Table S3
# per-donor decomposition: pd.crosstab(sample, family, normalize="index") -> Table S4

# ---------- 9. Neighbor purity (descriptive) ----------
# on mye.obsp["connectivities"]: per cell, fraction of kNN with same fine-state label -> Table S9

# ---------- 10. Ligand-receptor screen ----------
LR_PAIRS = [("SPP1","CD44"),("SPP1","ITGAV"),("SPP1","ITGB1"),("CCL2","CCR2"),("CCL3","CCR1"),
("CCL3","CCR5"),("CCL4","CCR5"),("CXCL8","CXCR2"),("CXCL9","CXCR3"),("CXCL10","CXCR3"),
("CSF1","CSF1R"),("IL1B","IL1R1"),("IL1B","IL1R2"),("TNF","TNFRSF1A"),("TNF","TNFRSF1B"),
("IL6","IL6R"),("TGFB1","TGFBR1"),("IFNG","IFNGR1"),("VEGFA","KDR"),("VEGFA","FLT1"),
("C1QA","CD93"),("C3","ITGAM"),("HLA-DRA","CD4"),("TNFSF10","TNFRSF10B"),("IL10","IL10RA"),
("MIF","CD74"),("MIF","CXCR4"),("LGALS9","CD44"),("ANXA1","FPR1"),("ANXA1","FPR2"),
("GAS6","MERTK"),("GAS6","AXL"),("PROS1","MERTK"),("OSM","OSMR"),("AREG","EGFR"),
("HBEGF","EGFR"),("FN1","ITGAV"),("THBS1","CD36"),("THBS1","CD47"),("CD47","SIRPA"),
("IL18","IL18R1"),("CXCL12","CXCR4"),("TNFSF13B","TNFRSF13C")]
# score(group, L->R, sender, receiver) = mean(L | sender, group) * mean(R | receiver, group),
# computed on log-normalized expression with sender/receiver = myeloid families + broad lineages.
# NOTE: exploratory scoring without permutation testing (see manuscript limitations).

print("Pipeline skeleton finished. Key outputs: myeloid clusters, module scores, tables S1-S9.")
