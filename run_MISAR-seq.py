import networkx as nx
import scanpy as sc
import pandas as pd
import torch
import os
import numpy as np
from STEF.model import STEF
from STEF.Trainer import Trainer
from STEF.utils import search_res, seed_torch
from STEF.adata_prepare import data_prepare


training_args = {
    'lam_data': 1,
    'lam_kl': 1,
    'lam_graph': 1,
    'lam_spatial': 0.5,
    'lam_share': 1,
    'lam_private': 1,
    'lam_hsic': 1,
    'lam_align': 0.02,
    'lr': 4e-3,
    'optim': "Adam",
    'PRINT_LOSS_INTERVAL': 10,
    'cutoff': 1.3,  # 1.3 for embryo
    'KNN_neighbors': 10,  # 10 for E18.5, 1 for mouse brain
    'p_mask': 0.4,  # 0.2 for mouse brain; 0.4 for embryo
    'seed': 2025,
    'latent_dim': 50,  # 50 for mouse brain, 40 for embryo, E18.5
}

device = 'cuda' if torch.cuda.is_available() else 'cpu'

data_path = r'D:\SPIDER-data\MISAR-seq'
rna = sc.read_h5ad(data_path + r'/rna-10000.h5ad')
epg = sc.read_h5ad(data_path + r'/atac-10000.h5ad')
guidance = nx.read_graphml(data_path + r'/guidance-10000.graphml.gz')
rna.obsm['spatial'] = epg.obsm['spatial'] = rna.obs[['array_col', 'array_row']].to_numpy()
epg = epg[rna.obs_names, :]
epg = epg[:, epg.var.query('highly_variable').index]

adatas = {'rna': rna, 'epg': epg}

graph, graph_norm, neg_graph, linked_features, unlinked_features = data_prepare(adatas, training_args,
                                                                                  use_rep={'rna': 'X_pca', 'epg': 'X_lsi'},
                                                                                  guidance=guidance)

guidance_hvf = guidance.subgraph(linked_features[0] + linked_features[1]).copy()

all_features = [rna.var.query("highly_variable").index.tolist(), epg.var.query("highly_variable").index.tolist()]
rep_dim = [rna.obsm['X_pca'].shape[1], epg.obsm['X_lsi'].shape[1]]

print("Data info: dim of all_features: {}, {}\n"
      "dim of unlinked features: {}, {}\n"
      "dim of linked features: {}, {}".format(len(all_features[0]), len(all_features[1]), len(unlinked_features[0]),
                                              len(unlinked_features[1]), len(linked_features[0]),
                                              len(linked_features[1])))

configs = {'use_layers': ['counts', None],
           'use_rep': ["X_pca", "X_lsi"], 'rep_dim': rep_dim,
           'KNN_neighbors': training_args['KNN_neighbors'], 'cutoff': training_args['cutoff'],
           'features': all_features,
           }

seed_torch(training_args['seed'], device)

vertices = pd.Index(linked_features[0] + linked_features[1])

train_fit_kws = training_args.copy()
epoch = 300
train_fit_kws.update({'max_epochs': epoch, 'patience': 10, 'modality_config': configs})

modalities = {
    'rna': {'features': rna.var.query("highly_variable").index.to_numpy().tolist(),
            'prob_model': 'ZINB', 'cell_types': None, 'rep_dim': rna.obsm['X_pca'].shape[1],
            'linked_features': linked_features[0], 'unlinked_features': unlinked_features[0], },

    'epg': {'features': epg.var.query("highly_variable").index.to_numpy().tolist(),
            'prob_model': 'ZIP', 'cell_types': None, 'rep_dim': epg.obsm['X_lsi'].shape[1],
            'linked_features': linked_features[1], 'unlinked_features': unlinked_features[1], }
}

model = STEF(modalities=modalities, latent_dim=training_args['latent_dim'],
             var_names={'rna': rna.var_names, 'epg': epg.var_names}, vertices=vertices)
model.relocate()
print(model)
trainer = Trainer(adatas=[adatas['rna'], adatas['epg']], graph=guidance, net=model, train_args=train_fit_kws, vertices=vertices,
                  modalities=modalities, spatial_graph=[graph['rna'], graph['epg']], spatial_graph_norm=[graph_norm['rna'], graph_norm['epg']],
                  spatial_neg_graph=[neg_graph['rna'], neg_graph['epg']])
trainer.fit(result_dir=data_path)

rna.obs['domain'] = ['rna'] * rna.shape[0]
epg.obs['domain'] = ['epg'] * epg.shape[0]

print('#### Performing Cluster ####')

fusion_feature = np.array(model.encode_multimodal(adatas=[rna, epg], args=configs, graph_list=[graph['rna'], graph['epg']],
                                                  graph_norm_list=[graph_norm['rna'], graph_norm['epg']],
                                                  neg_graph=[neg_graph['rna'], neg_graph['epg']]))
adata = sc.AnnData(X=fusion_feature, obs=rna.obs)
adata.obsm['fusion'] = adata.X
adata.obsm['spatial'] = rna.obsm['spatial']

res = search_res(adata, use_rep='X', method='leiden', n_clusters=14)
sc.pp.neighbors(adata, use_rep='X', n_neighbors=30)
sc.tl.leiden(adata, resolution=res, n_iterations=2, key_added="leiden")

import squidpy as sq
import scanpy as sc
import numpy as np
from sklearn.preprocessing import OneHotEncoder

encoder = OneHotEncoder()
pred = encoder.fit_transform(adata.obs['leiden'].to_numpy().reshape([-1, 1]))
pred = sc.AnnData(X=pred)
pred.obsm['spatial'] = adata.obsm['spatial']
sq.gr.spatial_neighbors(pred, coord_type="generic", spatial_key="spatial", delaunay=True)
sq.gr.spatial_autocorr(pred, mode='moran')
print("Mean MoranI: {}".format(pred.uns['moranI']['I'].mean()))

from matplotlib.colors import ListedColormap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
ax = sc.pl.spatial(adata, color='leiden', spot_size=1.,
                   show=False)

plt.savefig(os.path.join(data_path, 'SPIDER.svg'), format='svg')
plt.close()

adata.write_h5ad(os.path.join(data_path, '/SPIDER.h5ad'))
