"""Build a PBMC digital-cell state space from the 10x PBMC 3k dataset.

Outputs a processed AnnData object, cell-type annotation table, and figures used
in the course presentation. The script is deterministic except for Leiden/UMAP.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"
PROC_DIR = ROOT / "data" / "processed"
for directory in (FIG_DIR, TABLE_DIR, PROC_DIR):
    directory.mkdir(parents=True, exist_ok=True)

sc.settings.verbosity = 2
sc.settings.set_figure_params(dpi=140, facecolor="white", frameon=False)

# 1. Data and quality control
matrix_dir = ROOT / "data" / "raw" / "filtered_gene_bc_matrices" / "hg19"
if not matrix_dir.exists():
    raise FileNotFoundError(
        "Missing 10x matrix. Download PBMC 3k from the URL documented in README.md "
        "and extract it under data/raw/."
    )
adata = sc.read_10x_mtx(matrix_dir, var_names="gene_symbols", cache=True)
adata.var_names_make_unique()
adata.var["mt"] = adata.var_names.str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, key, label in zip(
    axes,
    ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
    ["Detected genes", "UMI counts", "Mitochondrial reads (%)"],
):
    ax.hist(adata.obs[key], bins=50, color="#4C78A8", edgecolor="white")
    ax.set_xlabel(label)
    ax.set_ylabel("Cells")
fig.tight_layout()
fig.savefig(FIG_DIR / "01_qc_distributions.png", bbox_inches="tight")
plt.close(fig)

# Conservative QC thresholding for this already curated benchmark dataset.
adata = adata[adata.obs.n_genes_by_counts > 200].copy()
adata = adata[adata.obs.n_genes_by_counts < 2500].copy()
adata = adata[adata.obs.pct_counts_mt < 8].copy()

# 2. Normalization and low-dimensional state representation
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
adata.raw = adata
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
adata = adata[:, adata.var.highly_variable].copy()
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, svd_solver="arpack", random_state=42)
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=40, random_state=42)
sc.tl.umap(adata, min_dist=0.35, random_state=42)
sc.tl.leiden(adata, resolution=0.55, key_added="leiden", flavor="igraph", n_iterations=2, random_state=42)

# 3. Cluster annotation. Labels are assigned from the ranked marker genes below.
# At this resolution PBMC3k has six robust groups; the cytotoxic lymphocyte
# cluster contains both NK and CD8 T cells, so we preserve that biological caveat.
cluster_to_type = {
    "0": "T cells",
    "1": "B cells",
    "2": "CD14+ monocytes",
    "3": "Megakaryocytes",
    "4": "NK / cytotoxic T cells",
    "5": "Dendritic cells",
}
adata.obs["cell_type"] = adata.obs["leiden"].map(cluster_to_type).astype("category")

# Cell-state programs support within-cell-type comparisons in the state space.
state_programs = {
    "IFN_response": ["ISG15", "IFIT1", "IFIT3", "IFI6", "MX1", "OAS1"],
    "Cytotoxicity": ["NKG7", "GNLY", "PRF1", "GZMB", "CTSW"],
    "Antigen_presentation": ["HLA-DRA", "HLA-DPA1", "HLA-DPB1", "CD74"],
}
for state, genes in state_programs.items():
    sc.tl.score_genes(
        adata,
        gene_list=[gene for gene in genes if gene in adata.raw.var_names],
        score_name=state,
        use_raw=True,
    )

# 4. Save key views of the learned cell-state manifold.
sc.pl.umap(adata, color="leiden", legend_loc="on data", title="Leiden clusters", show=False)
plt.savefig(FIG_DIR / "02_umap_clusters.png", bbox_inches="tight", dpi=180)
plt.close()
sc.pl.umap(adata, color="cell_type", legend_loc="right margin", title="PBMC cell-type annotation", show=False)
plt.savefig(FIG_DIR / "03_umap_cell_types.png", bbox_inches="tight", dpi=180)
plt.close()
sc.pl.umap(adata, color="Cytotoxicity", cmap="magma", title="Cytotoxicity state program", show=False)
plt.savefig(FIG_DIR / "05_umap_cytotoxicity_state.png", bbox_inches="tight", dpi=180)
plt.close()

sc.tl.rank_genes_groups(adata, groupby="leiden", method="wilcoxon", use_raw=True)
sc.pl.rank_genes_groups(adata, n_genes=12, sharey=False, show=False)
plt.savefig(FIG_DIR / "04_cluster_markers.png", bbox_inches="tight", dpi=180)
plt.close()

summary = (
    adata.obs.groupby(["leiden", "cell_type"], observed=True)
    .size()
    .reset_index(name="n_cells")
    .sort_values("n_cells", ascending=False)
)
summary.to_csv(TABLE_DIR / "cluster_cell_type_summary.csv", index=False)
adata.write_h5ad(PROC_DIR / "pbmc3k_digital_cell.h5ad")

print(f"Final cells: {adata.n_obs}; highly variable genes: {adata.n_vars}")
print(summary.to_string(index=False))
