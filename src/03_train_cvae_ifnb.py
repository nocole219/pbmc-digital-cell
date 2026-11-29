"""Train a conditional VAE on PBMC counts and predict IFN-beta response.

Strict benchmark: patient_1015 is never seen during training. The test task is
to convert its control-cell expression profiles into IFN-beta profiles.
"""
from pathlib import Path
import json, random
import numpy as np, pandas as pd, scanpy as sc, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

ROOT=Path(__file__).resolve().parents[1]; RAW=ROOT/'data/raw/kang_2018.h5ad'
FIG=ROOT/'results/figures'; TAB=ROOT/'results/tables'; MODEL=ROOT/'models'
for d in [FIG,TAB,MODEL]: d.mkdir(parents=True,exist_ok=True)
seed=42; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
ad=sc.read_h5ad(RAW); ad.obs['condition']=ad.obs.label.map({'ctrl':'Control','stim':'IFN-beta'}).astype(str)
ad.obs['patient']=ad.obs.replicate.astype(str); ad.obs['cell_type']=ad.obs.cell_type.astype(str)
sc.pp.normalize_total(ad,target_sum=1e4); sc.pp.log1p(ad); sc.pp.highly_variable_genes(ad,n_top_genes=1000,flavor='seurat',subset=True)
X=ad.X.toarray().astype('float32') if hasattr(ad.X,'toarray') else ad.X.astype('float32')
ct=pd.Categorical(ad.obs.cell_type); cond=pd.Categorical(ad.obs.condition)
train_mask=(ad.obs.patient!='patient_1015').values; test_ctrl=((ad.obs.patient=='patient_1015')&(ad.obs.condition=='Control')).values; test_stim=((ad.obs.patient=='patient_1015')&(ad.obs.condition=='IFN-beta')).values
device='mps' if torch.backends.mps.is_available() else 'cpu'
class CVAE(nn.Module):
 def __init__(self,g,nct):
  super().__init__(); self.enc=nn.Sequential(nn.Linear(g+nct+2,512),nn.ReLU(),nn.Dropout(.1),nn.Linear(512,128),nn.ReLU()); self.mu=nn.Linear(128,16); self.lv=nn.Linear(128,16); self.dec=nn.Sequential(nn.Linear(16+nct+2,128),nn.ReLU(),nn.Linear(128,512),nn.ReLU(),nn.Linear(512,g))
 def forward(self,x,c,t):
  q=self.enc(torch.cat([x,c,t],1)); m,l=self.mu(q),self.lv(q); z=m+torch.randn_like(m)*torch.exp(.5*l); return self.dec(torch.cat([z,c,t],1)),m,l
 def predict(self,x,c,t0,t1):
  q=self.enc(torch.cat([x,c,t0],1)); return self.dec(torch.cat([self.mu(q),c,t1],1))
def onehot(a,n): return np.eye(n,dtype='float32')[a]
ct_oh=onehot(ct.codes,len(ct.categories)); co_oh=onehot(cond.codes,2)
ds=TensorDataset(torch.tensor(X[train_mask]),torch.tensor(ct_oh[train_mask]),torch.tensor(co_oh[train_mask])); dl=DataLoader(ds,batch_size=256,shuffle=True)
net=CVAE(X.shape[1],len(ct.categories)).to(device); opt=torch.optim.Adam(net.parameters(),lr=1e-3); hist=[]
for epoch in range(30):
 net.train(); total=0
 for x,c,t in dl:
  x,c,t=x.to(device),c.to(device),t.to(device); rec,m,l=net(x,c,t); loss=((rec-x)**2).mean()+.001*(-.5*(1+l-m.pow(2)-l.exp()).sum(1).mean()); opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(x)
 hist.append(total/len(ds))
torch.save({'state_dict':net.state_dict(),'genes':ad.var_names.tolist(),'cell_types':ct.categories.tolist()},MODEL/'ifnb_cvae.pt')
net.eval(); idx=np.where(test_ctrl)[0]; target=np.zeros((len(idx),2),dtype='float32'); target[:,1]=1
with torch.no_grad(): pred=net.predict(torch.tensor(X[idx]).to(device),torch.tensor(ct_oh[idx]).to(device),torch.tensor(co_oh[idx]).to(device),torch.tensor(target).to(device)).cpu().numpy()
cd4='CD4 T cells'; pred_mean=pred[ad.obs.cell_type.iloc[idx].values==cd4].mean(0); real_mean=X[test_stim & (ad.obs.cell_type.values==cd4)].mean(0)
# Linear baseline learned from training CD4 cells.
tr_cd4=train_mask&(ad.obs.cell_type.values==cd4); delta=X[tr_cd4&(ad.obs.condition.values=='IFN-beta')].mean(0)-X[tr_cd4&(ad.obs.condition.values=='Control')].mean(0); base=X[idx][ad.obs.cell_type.iloc[idx].values==cd4].mean(0)+delta
metrics=pd.DataFrame([{'model':'PCA/mean-shift baseline','gene_pearson':np.corrcoef(base,real_mean)[0,1],'gene_mse':mean_squared_error(real_mean,base)},{'model':'Conditional VAE','gene_pearson':np.corrcoef(pred_mean,real_mean)[0,1],'gene_mse':mean_squared_error(real_mean,pred_mean)}]); metrics.to_csv(TAB/'cvae_benchmark.csv',index=False)
plt.figure(figsize=(6,4)); plt.plot(hist,color='#2F80ED'); plt.xlabel('Epoch');plt.ylabel('Training loss');plt.title('Conditional VAE training');plt.tight_layout();plt.savefig(FIG/'09_cvae_training_loss.png',dpi=180);plt.close()
plt.figure(figsize=(5,5));plt.scatter(real_mean,pred_mean,s=5,alpha=.35,color='#16A6A0');lo=min(real_mean.min(),pred_mean.min());hi=max(real_mean.max(),pred_mean.max());plt.plot([lo,hi],[lo,hi],'--',color='gray');plt.xlabel('Observed IFN-beta mean expression');plt.ylabel('CVAE predicted mean expression');plt.title(f'CD4 T, held-out donor r={metrics.iloc[1,1]:.2f}');plt.tight_layout();plt.savefig(FIG/'10_cvae_prediction_scatter.png',dpi=180);plt.close()
plt.figure(figsize=(6,4)); plt.bar(metrics['model'],metrics['gene_pearson'],color=['#7897B2','#16A6A0']);plt.ylim(.9,1.0);plt.ylabel('Gene-wise Pearson correlation');plt.title('Held-out donor benchmark');plt.xticks(rotation=12,ha='right');plt.tight_layout();plt.savefig(FIG/'11_cvae_benchmark.png',dpi=180);plt.close()
json.dump({'seed':seed,'heldout_patient':'patient_1015','epochs':30,'genes':int(X.shape[1]),'device':device},open(MODEL/'ifnb_cvae_config.json','w'))
print(metrics.to_string(index=False))
