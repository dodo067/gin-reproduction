"""Test accuracies reported in Table 1 of Xu et al. (2019), mean ± std over 10 folds (%)."""

PAPER_TABLE1 = {
    # model: {dataset: (mean, std)}
    "WL subtree": {"IMDB-BINARY": (73.8, 3.9), "IMDB-MULTI": (50.9, 3.8), "REDDIT-BINARY": (81.0, 3.1),
                   "REDDIT-MULTI-5K": (52.5, 2.1), "COLLAB": (78.9, 1.9), "MUTAG": (90.4, 5.7),
                   "PROTEINS": (75.0, 3.1), "PTC_MR": (59.9, 4.3), "NCI1": (86.0, 1.8)},
    "GIN-0": {"IMDB-BINARY": (75.1, 5.1), "IMDB-MULTI": (52.3, 2.8), "REDDIT-BINARY": (92.4, 2.5),
              "REDDIT-MULTI-5K": (57.5, 1.5), "COLLAB": (80.2, 1.9), "MUTAG": (89.4, 5.6),
              "PROTEINS": (76.2, 2.8), "PTC_MR": (64.6, 7.0), "NCI1": (82.7, 1.7)},
    "GIN-eps": {"IMDB-BINARY": (74.3, 5.1), "IMDB-MULTI": (52.1, 3.6), "REDDIT-BINARY": (92.2, 2.3),
                "REDDIT-MULTI-5K": (57.0, 1.7), "COLLAB": (80.1, 1.9), "MUTAG": (89.0, 6.0),
                "PROTEINS": (75.9, 3.8), "PTC_MR": (63.7, 8.2), "NCI1": (82.7, 1.6)},
    "SUM-1-LAYER": {"IMDB-BINARY": (74.1, 5.0), "IMDB-MULTI": (52.2, 2.4), "REDDIT-BINARY": (90.0, 2.7),
                    "REDDIT-MULTI-5K": (55.1, 1.6), "COLLAB": (80.6, 1.9), "MUTAG": (90.0, 8.8),
                    "PROTEINS": (76.2, 2.6), "PTC_MR": (63.1, 5.7), "NCI1": (82.0, 1.5)},
    "MEAN-MLP": {"IMDB-BINARY": (73.7, 3.7), "IMDB-MULTI": (52.3, 3.1), "REDDIT-BINARY": (50.0, 0.0),
                 "REDDIT-MULTI-5K": (20.0, 0.0), "COLLAB": (79.2, 2.3), "MUTAG": (83.5, 6.3),
                 "PROTEINS": (75.5, 3.4), "PTC_MR": (66.6, 6.9), "NCI1": (80.9, 1.8)},
    "MEAN-1-LAYER": {"IMDB-BINARY": (74.0, 3.4), "IMDB-MULTI": (51.9, 3.8), "REDDIT-BINARY": (50.0, 0.0),
                     "REDDIT-MULTI-5K": (20.0, 0.0), "COLLAB": (79.0, 1.8), "MUTAG": (85.6, 5.8),
                     "PROTEINS": (76.0, 3.2), "PTC_MR": (64.2, 4.3), "NCI1": (80.2, 2.0)},
    "MAX-MLP": {"IMDB-BINARY": (73.2, 5.8), "IMDB-MULTI": (51.1, 3.6), "MUTAG": (84.0, 6.1),
                "PROTEINS": (76.0, 3.2), "PTC_MR": (64.6, 10.2), "NCI1": (77.8, 1.3)},
    "MAX-1-LAYER": {"IMDB-BINARY": (72.3, 5.3), "IMDB-MULTI": (50.9, 2.2), "MUTAG": (85.1, 7.6),
                    "PROTEINS": (75.9, 3.2), "PTC_MR": (63.9, 7.7), "NCI1": (77.7, 1.5)},
}

DISPLAY = {
    "GIN-0": "GIN-0 (Sum–MLP)",
    "GIN-eps": r"GIN-$\epsilon$",
    "SUM-1-LAYER": "Sum–1-layer",
    "MEAN-MLP": "Mean–MLP",
    "MEAN-1-LAYER": "Mean–1-layer (GCN)",
    "MAX-MLP": "Max–MLP",
    "MAX-1-LAYER": "Max–1-layer (GraphSAGE)",
}

SHORT_DS = {"MUTAG": "MUTAG", "PTC_MR": "PTC", "PROTEINS": "PROTEINS", "NCI1": "NCI1",
            "IMDB-BINARY": "IMDB-B", "IMDB-MULTI": "IMDB-M", "REDDIT-BINARY": "RDT-B",
            "REDDIT-MULTI-5K": "RDT-M5K", "COLLAB": "COLLAB"}
