"""PBMC digital-cell prototype inference.

Input: an AnnData (.h5ad) expression matrix with gene symbols in var_names.
Output: per-cell type, state-program scores, PCA state coordinates, and an
IFN-beta transition direction. This is an IFN-beta response prototype, not a
gene-knockout predictor.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.metrics import pairwise_distances_argmin

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/processed/pbmc3k_digital_cell.h5ad"
OUT = ROOT / "results/tables"
PROGRAMS = {
    "IFN_response": ["ISG15", "IFIT1", "IFIT3", "IFI6", "MX1", "OAS1"],
    "Cytotoxicity": ["NKG7", "GNLY", "PRF1", "GZMB", "CTSW"],
    "Antigen_presentation": ["HLA-DRA", "HLA-DPA1", "HLA-DPB1", "CD74"],
}

def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)

def load_and_normalize(path: Path) -> sc.AnnData:
    adata = sc.read_h5ad(path)
    adata.var_names = adata.var_names.astype(str)
    adata.var_names_make_unique()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata

def aligned_scaled_matrix(query: sc.AnnData, reference: sc.AnnData) -> np.ndarray:
    ref_genes = reference.var_names.to_list()
    index = {g: i for i, g in enumerate(query.var_names)}
    qx = dense(query.X).astype("float32")
    matrix = np.zeros((query.n_obs, len(ref_genes)), dtype="float32")
    for j, gene in enumerate(ref_genes):
        i = index.get(gene)
        if i is not None:
            matrix[:, j] = qx[:, i]
    mean = reference.var["mean"].to_numpy(dtype="float32")
    std = reference.var["std"].to_numpy(dtype="float32")
    return np.clip((matrix - mean) / np.where(std == 0, 1, std), -10, 10)

def program_score(query: sc.AnnData, genes: list[str]) -> np.ndarray:
    index = {g: i for i, g in enumerate(query.var_names)}
    valid = [index[g] for g in genes if g in index]
    if not valid:
        return np.full(query.n_obs, np.nan)
    return dense(query.X)[:, valid].mean(axis=1)

def infer(query_path: Path, output_path: Path) -> pd.DataFrame:
    if not REF.exists():
        raise FileNotFoundError(f"Reference atlas missing: {REF}. Run src/01_pbmc_state_space.py first.")
    ref = sc.read_h5ad(REF)
    query = load_and_normalize(query_path)
    scaled = aligned_scaled_matrix(query, ref)
    labels = ref.obs["cell_type"].astype(str).to_numpy()
    ref_x = dense(ref.X)
    types = sorted(pd.unique(labels))
    centroids = np.vstack([ref_x[labels == label].mean(axis=0) for label in types])
    nearest = pairwise_distances_argmin(scaled, centroids, metric="euclidean")
    pcs = ref.varm["PCs"][:, :2]
    coords = scaled @ pcs
    result = pd.DataFrame(index=query.obs_names.astype(str))
    result.index.name = "cell_id"
    result["predicted_cell_type"] = [types[i] for i in nearest]
    result["state_pca_1"] = coords[:, 0]
    result["state_pca_2"] = coords[:, 1]
    for name, genes in PROGRAMS.items():
        result[name] = program_score(query, genes)
    result["predicted_transition_direction"] = np.where(
        result["IFN_response"].fillna(0) >= result["IFN_response"].median(),
        "toward IFN-beta-response state",
        "lower IFN-beta-response state",
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path)
    return result

def main():
    parser = argparse.ArgumentParser(description="Run the PBMC digital-cell prototype.")
    parser.add_argument("--input", type=Path, default=REF, help="Input .h5ad with gene symbols in var_names.")
    parser.add_argument("--output", type=Path, default=OUT / "digital_cell_inference.csv")
    args = parser.parse_args()
    result = infer(args.input, args.output)
    print(f"Wrote {len(result)} cells to {args.output}")
    print(result.head().to_string())

if __name__ == "__main__":
    main()
