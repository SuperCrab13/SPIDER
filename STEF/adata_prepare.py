import scanpy as sc
from .graph import cal_spatial_net, negative_sampling
from typing import List, Mapping
import networkx as nx


def data_prepare(adatas: Mapping, train_args: Mapping, guidance: nx.Graph, use_rep: Mapping):
    linked_features = [list(set(guidance.nodes()) & set(adatas['rna'].var_names.tolist())),
                       list(set(guidance.nodes()) & set(adatas['epg'].var_names.tolist()))]

    all_features = [adatas['rna'].var.query("highly_variable").index.tolist(),
                    adatas['epg'].var.query("highly_variable").index.tolist()]
    unlinked_features = [list(set(all_f) - set(linked_f)) for all_f, linked_f in zip(all_features, linked_features)]
    rep_dim = {k: adatas[k].obsm[use_rep[k]].shape for k in adatas.keys()}

    print("Rep dim:", rep_dim)

    print("Data info: dim of all_features: {}, {}\n"
          "dim of unlinked features: {}, {}\n"
          "dim of linked features: {}, {}".format(len(all_features[0]), len(all_features[1]), len(unlinked_features[0]),
                                                  len(unlinked_features[1]), len(linked_features[0]),
                                                  len(linked_features[1])))
    graph, graph_norm, neg_graph = {}, {}, {}
    for k in adatas.keys():
        adata = adatas[k]
        g_norm, g = cal_spatial_net(adata, cutoff=train_args['cutoff'],
                                            KNN_neighbors=train_args['KNN_neighbors'],
                                            use_rep=use_rep[k], model='both')
        graph[k] = g
        graph_norm[k] = g_norm
        neg = negative_sampling(graph[k]._indices(), adata.shape[0])
        neg_graph[k] = neg

    return graph, graph_norm, neg_graph, linked_features, unlinked_features
