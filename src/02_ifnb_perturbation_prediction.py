"""Predict PBMC IFN-beta state shifts in a held-out donor.

The model represents a cell by PCA coordinates and learns a mean IFN-beta
displacement for each cell type from seven donors. It then applies that vector
to control cells from the held-out donor and compares the predicted shift with
the observed stimulation shift. This is an interpretable baseline, not a
CRISPR knock-out model.
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "kang_2018.h5ad"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"
PROC_DIR = ROOT / "data" / "processed"
for directory in (FIG_DIR, TABLE_DIR, PROC_DIR):
    directory.mkdir(parents=True, exist_ok=True)

if not RAW.exists():
    raise FileNotFoundError(f"Missing {RAW}. See README.md for the data source.")

adata = sc.read_h5ad(RAW)
adata.obs["condition"] = adata.obs["label"].astype(str).map({"ctrl": "Control", "stim": "IFN-beta"})
adata.obs["cell_type"] = adata.obs["cell_type"].astype(str)
adata.obs["patient"] = adata.obs["replicate"].astype(str)

# Keep frequent, paired populations. This removes rare groups without both
# conditions and makes the held-out test comparable across cell types.
cell_types = [
    "CD4 T cells", "CD8 T cells", "NK cells", "B cells",
    "CD14+ Monocytes", "FCGR3A+ Monocytes", "Dendritic cells",
]
adata = adata[adata.obs.cell_type.isin(cell_types)].copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000, flavor="seurat")
adata = adata[:, adata.var.highly_variable].copy()
sc.pp.scale(adata, max_value=10)
sc.tl.pca(adata, n_comps=30, svd_solver="arpack", random_state=42)
# sklearn backend avoids a platform-specific numba compilation failure in
# pynndescent on some macOS/Python 3.9 installations.
sc.pp.neighbors(adata, n_neighbors=15, n_pcs=30, transformer="sklearn")
sc.tl.umap(adata, min_dist=0.35, random_state=42)

holdout = "patient_1015"
train = adata[adata.obs.patient != holdout]
test = adata[adata.obs.patient == holdout]
latent_dim = 30
rows = []
vectors = []
for cell_type in cell_types:
    train_type = train[train.obs.cell_type == cell_type]
    test_type = test[test.obs.cell_type == cell_type]
    if min((train_type.obs.condition == "Control").sum(), (train_type.obs.condition == "IFN-beta").sum(),
           (test_type.obs.condition == "Control").sum(), (test_type.obs.condition == "IFN-beta").sum()) < 20:
        continue
    learned_shift = (
        train_type[train_type.obs.condition == "IFN-beta"].obsm["X_pca"][:, :latent_dim].mean(0)
        - train_type[train_type.obs.condition == "Control"].obsm["X_pca"][:, :latent_dim].mean(0)
    )
    observed_shift = (
        test_type[test_type.obs.condition == "IFN-beta"].obsm["X_pca"][:, :latent_dim].mean(0)
        - test_type[test_type.obs.condition == "Control"].obsm["X_pca"][:, :latent_dim].mean(0)
    )
    predicted_stim_centroid = test_type[test_type.obs.condition == "Control"].obsm["X_pca"][:, :latent_dim].mean(0) + learned_shift
    actual_stim_centroid = test_type[test_type.obs.condition == "IFN-beta"].obsm["X_pca"][:, :latent_dim].mean(0)
    cosine = float(cosine_similarity(learned_shift[None, :], observed_shift[None, :])[0, 0])
    rows.append({
        "cell_type": cell_type,
        "n_control_holdout": int((test_type.obs.condition == "Control").sum()),
        "n_stim_holdout": int((test_type.obs.condition == "IFN-beta").sum()),
        "shift_cosine_similarity": cosine,
        "centroid_error_pca": float(np.linalg.norm(predicted_stim_centroid - actual_stim_centroid)),
    })
    vectors.append((cell_type, learned_shift, observed_shift))

metrics = pd.DataFrame(rows).sort_values("shift_cosine_similarity", ascending=False)
metrics.to_csv(TABLE_DIR / "ifnb_heldout_prediction_metrics.csv", index=False)

# The UMAP is descriptive, while prediction evaluation remains in PCA space.
sc.pl.umap(adata, color=["cell_type", "condition"], wspace=0.45, show=False)
plt.savefig(FIG_DIR / "06_kang_umap_celltype_condition.png", bbox_inches="tight", dpi=180)
plt.close()

fig, ax = plt.subplots(figsize=(8.5, 4.5))
bars = ax.barh(metrics["cell_type"], metrics["shift_cosine_similarity"], color="#4C78A8")
ax.axvline(0, color="#555555", linewidth=0.8)
ax.set_xlabel("Cosine similarity: predicted vs observed IFN-beta shift")
ax.set_ylabel("")
ax.set_title(f"Held-out donor: {holdout}")
for bar, value in zip(bars, metrics["shift_cosine_similarity"]):
    ax.text(value + (0.02 if value >= 0 else -0.06), bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center", fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "07_ifnb_prediction_accuracy.png", bbox_inches="tight", dpi=180)
plt.close(fig)

# Gene-level evidence: use unscaled log-expression to rank IFN-beta response in monocytes.
de = sc.read_h5ad(RAW)
de = de[de.obs.cell_type == "CD14+ Monocytes"].copy()
de.obs["condition"] = de.obs["label"].astype(str).map({"ctrl": "Control", "stim": "IFN-beta"})
sc.pp.normalize_total(de, target_sum=1e4)
sc.pp.log1p(de)
sc.tl.rank_genes_groups(de, groupby="condition", groups=["IFN-beta"], reference="Control", method="wilcoxon")
de_table = sc.get.rank_genes_groups_df(de, group="IFN-beta").head(20)
de_table.to_csv(TABLE_DIR / "ifnb_monocyte_top_genes.csv", index=False)
sc.pl.rank_genes_groups(de, n_genes=15, sharey=False, show=False)
plt.savefig(FIG_DIR / "08_ifnb_monocyte_markers.png", bbox_inches="tight", dpi=180)
plt.close()

adata.write_h5ad(PROC_DIR / "kang_ifnb_state_space.h5ad")
print(f"Cells used: {adata.n_obs}; genes after HVG selection: {adata.n_vars}")
print(metrics.to_string(index=False))
