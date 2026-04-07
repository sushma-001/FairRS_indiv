import torch

from src.data_loader import prepare_data
from src.graph_builder import build_graph
from src.lightgcn import LightGCN
from src.sampler import BPRSampler
from src.train import train
from src.evaluation import evaluate_fairness
from src.bias_analysis import run_bias_analysis

train_interactions, val_interactions, test_interactions, age_dict, item_category, num_users, num_items = prepare_data()

print("Users:", num_users)
print("Items:", num_items)
print("Train interactions:", len(train_interactions))
print("Val interactions:", len(val_interactions))
print("Test interactions:", len(test_interactions))
print("Example age groups:", list(age_dict.items())[:5])

adj = build_graph(train_interactions, num_users, num_items)

model = LightGCN(num_users, num_items)

sampler = BPRSampler(train_interactions, num_items, age_dict)

train(
    model,
    adj,
    sampler,
    train_interactions,
    val_interactions,
    age_dict
)

print("\n=== FINAL TEST EVALUATION ===")
recall, precision, ndcg, user_ndcgs = evaluate_fairness(
    model,
    adj,
    train_interactions,
    test_interactions,
    k=20
)

print(f"Test Recall@20: {recall:.4f}")
print(f"Test Precision@20: {precision:.4f}")
print(f"Test NDCG@20: {ndcg:.4f}")

run_bias_analysis(
    user_ndcgs=user_ndcgs,
    train_interactions=train_interactions,
    num_users=num_users,
    num_items=num_items,
    name="LightGCN"
)