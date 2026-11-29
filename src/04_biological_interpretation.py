"""Biological interpretation of the held-out IFN-beta CD4 T-cell response."""
from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW, TAB, FIG = ROOT / "data/raw/kang_2018.h5ad", ROOT / "results/tables", ROOT / "results/figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
ad = sc.read_h5ad(RAW)
ad.obs["condition"] = ad.obs["label"].map({"ctrl": "Control", "stim": "IFN-beta"})
mask = (ad.obs["replicate"].astype(str) == "patient_1015") & (ad.obs["cell_type"].astype(str) == "CD4 T cells")
cd4 = ad[mask].copy()
sc.pp.normalize_total(cd4, target_sum=1e4); sc.pp.log1p(cd4)
X = cd4.X.toarray() if hasattr(cd4.X, "toarray") else np.asarray(cd4.X)
stim = cd4.obs["condition"].eq("IFN-beta").to_numpy()
summary = pd.DataFrame({"gene": cd4.var_names.astype(str), "mean_control_log1p": X[~stim].mean(0), "mean_ifnb_log1p": X[stim].mean(0)})
summary["delta_log1p"] = summary["mean_ifnb_log1p"] - summary["mean_control_log1p"]
summary.sort_values("delta_log1p", ascending=False).to_csv(TAB / "ifnb_cd4_heldout_gene_response.csv", index=False)
signature = ["IFIT1", "IFIT2", "IFIT3", "ISG15", "MX1", "OAS1", "STAT1"]
sig = summary.set_index("gene").reindex(signature).dropna().reset_index()
sig.to_csv(TAB / "ifnb_signature_heldout_cd4.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4.4)); y = np.arange(len(sig))
ax.barh(y-.18, sig.mean_control_log1p, .35, label="Control", color="#7897B2")
ax.barh(y+.18, sig.mean_ifnb_log1p, .35, label="IFN-beta", color="#E76F51")
ax.set_yticks(y, sig.gene); ax.invert_yaxis(); ax.set_xlabel("Mean log1p normalized expression")
ax.set_title("Held-out CD4 T cells: canonical IFN response"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIG / "12_ifnb_signature_heldout_cd4.png", dpi=180); plt.close(fig)
print("Held-out CD4 T cells:", int((~stim).sum()), "control,", int(stim.sum()), "IFN-beta")
print(sig[["gene", "delta_log1p"]].to_string(index=False))
