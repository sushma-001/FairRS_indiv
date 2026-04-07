import torch
import torch.optim as optim
from tqdm import tqdm
from src.evaluation import evaluate_fairness

# def bpr_loss(pos_scores, neg_scores):

#     loss = -torch.mean(
#         torch.log(torch.sigmoid(pos_scores - neg_scores))
#     )

#     return loss

def bpr_loss(pos_scores, neg_scores, model, reg_lambda=1e-4):

    loss = -torch.mean(
        torch.log(torch.sigmoid(pos_scores - neg_scores))
    )

    reg_loss = (
        model.user_embedding.weight.norm(2).pow(2) +
        model.item_embedding.weight.norm(2).pow(2)
    ) / 2

    return loss + reg_lambda * reg_loss

def train(model, adj, sampler, train_interactions, val_interactions, age_dict, epochs=20, batch_size=128, lr=0.001):

    optimizer = optim.Adam(model.parameters(), lr=lr)

    model.train()
    
    for epoch in range(epochs):

        total_loss = 0

        for _ in tqdm(range(len(sampler.users) // batch_size)):

            users, pos, neg = sampler.sample(batch_size)

            users = torch.LongTensor(users)
            pos = torch.LongTensor(pos)
            neg = torch.LongTensor(neg)

            pos_scores, neg_scores = model(users, pos, neg, adj)

            # loss = bpr_loss(pos_scores, neg_scores)
            loss = bpr_loss(pos_scores, neg_scores, model)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

        # Evaluate every 5 epochs
        if (epoch + 1) % 5 == 0:

            print("Evaluating Validation Set...")

            recall, precision, ndcg, _ = evaluate_fairness(
                model,
                adj,
                train_interactions,
                val_interactions,
                k=20
            )

            print(f"Val Recall@20: {recall:.4f}")
            print(f"Val Precision@20: {precision:.4f}")
            print(f"Val NDCG@20: {ndcg:.4f}")
            print("-" * 50)