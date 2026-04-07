import torch
import numpy as np
from collections import defaultdict

def evaluate_fairness(model, adj, train_interactions, test_interactions, k=20):

    model.eval()

    with torch.no_grad():

        users_emb, items_emb = model.propagate(adj)

        train_dict = {}
        for u, i in train_interactions:
            train_dict.setdefault(u, set()).add(i)

        test_dict = {}
        for u, i in test_interactions:
            test_dict.setdefault(u, set()).add(i)

        recalls = []
        precisions = []
        ndcgs = []

        user_ndcgs = {}

        for user in test_dict.keys():

            user_embedding = users_emb[user]
            scores = torch.matmul(user_embedding, items_emb.T)

            # Remove training items
            train_items = train_dict.get(user, set())
            scores[list(train_items)] = -1e9

            _, top_k = torch.topk(scores, k)

            recommended = top_k.cpu().numpy()
            relevant = test_dict[user]

            # ---------- Recall & Precision ----------
            hit = len(set(recommended) & relevant)
            recall = hit / len(relevant)
            precision = hit / k
            
            recalls.append(recall)
            precisions.append(precision)

            # ---------- NDCG ----------
            dcg = 0
            for idx, item in enumerate(recommended):
                if item in relevant:
                    dcg += 1 / np.log2(idx + 2)

            ideal_dcg = sum(
                1 / np.log2(i + 2)
                for i in range(min(len(relevant), k))
            )

            ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0
            ndcgs.append(ndcg)

            # Store user ndcg
            user_ndcgs[user] = ndcg

        # ---------- Final Metrics ----------
        recall_avg = np.mean(recalls) if len(recalls) > 0 else 0
        precision_avg = np.mean(precisions) if len(precisions) > 0 else 0
        ndcg_avg = np.mean(ndcgs) if len(ndcgs) > 0 else 0

        return recall_avg, precision_avg, ndcg_avg, user_ndcgs