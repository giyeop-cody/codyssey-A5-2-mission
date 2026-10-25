"""PCA 투영 손실을 정량화하고 3D/원특성 프로파일을 보조 산출물로 추가."""
import sys,pathlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from config import SEED,FEATURES
from src._common import ensure_data
from src.cluster import cluster_input,fit_scaler,kmeans

def main():
 df=ensure_data();X=cluster_input(df);Xs=fit_scaler(X).transform(X)
 selection=json.loads((ROOT/'reports/k_selection.json').read_text())
 # Existing choice is kept; supplementary display never changes the clustering inputs.
 k=selection['choice']['chosen_k']
 km=kmeans(Xs,k);p=PCA(random_state=SEED).fit(Xs);Z=p.transform(Xs)
 fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(111,projection='3d')
 for c in range(k):
  points=Z[km.labels_==c,:3]
  ax.scatter(*points.T,s=3,alpha=.25,label=f'Cluster {c}')
 ax.legend(markerscale=3)
 ax.set(xlabel='PC1',ylabel='PC2',zlabel='PC3',title=f'PCA 3D: explained variance {p.explained_variance_ratio_[:3].sum():.1%}; k={k}')
 fig.tight_layout();fig.savefig(ROOT/'figures/pca-3d-supplement.png',dpi=140);plt.close(fig)
 means=np.stack([Xs[km.labels_==c].mean(0) for c in range(k)])
 fig,ax=plt.subplots(figsize=(9,4));im=ax.imshow(means,cmap='coolwarm',vmin=-2,vmax=2)
 ax.set_xticks(range(len(FEATURES)),FEATURES,rotation=25,ha='right');ax.set_yticks(range(k),[f'Cluster {c}' for c in range(k)])
 ax.set_title('Original feature profiles after robust scaling (not PCA separation)');fig.colorbar(im,ax=ax,label='robust-scaled mean')
 fig.tight_layout();fig.savefig(ROOT/'figures/cluster-profile-supplement.png',dpi=140);plt.close(fig)
 out={'chosen_k':k,'evr_2d':float(p.explained_variance_ratio_[:2].sum()),'evr_3d':float(p.explained_variance_ratio_[:3].sum()),
      'profiles':{str(i):dict(zip(FEATURES,row.tolist())) for i,row in enumerate(means)},
      'policy':'Do not change data or select a projection to claim false separation. PCA is fitted to all six robust-scaled inputs. Separation is measured, not inferred from colors; 3D and profiles are supplementary.'}
 (ROOT/'reports/projection-review.json').write_text(json.dumps(out,indent=2));print(out['evr_2d'],out['evr_3d'])
if __name__=='__main__':main()
