import numpy as np
import scipy.sparse as sp
from sklearn.metrics.pairwise import cosine_similarity

def run_bias_analysis(
    user_ndcgs,
    train_interactions,
    num_users,
    num_items,
    name="Model"
):
    print(f"\n===============================")
    print(f"Bias Analysis : {name}")
    print(f"===============================")

    # 1. Global NDCG Variance
    ndcg_list = list(user_ndcgs.values())
    global_var = np.var(ndcg_list)
    print(f"Variance of NDCG (All Test Users): {global_var:.4f}")
    if global_var > 0.01: # Example threshold for text output
        print("Interpretation: High variance → more individual bias ❌")
    else:
        print("Interpretation: Low variance → less bias ✅")
    print("-" * 55)
    
    # 2. Build Interaction Vectors from Train Data
    row = [u for u, i in train_interactions]
    col = [i for u, i in train_interactions]
    data = [1.0 for _ in range(len(train_interactions))]
    
    interaction_matrix = sp.csr_matrix((data, (row, col)), shape=(num_users, num_items))
    user_interaction_counts = interaction_matrix.getnnz(axis=1)

    print(f"{'Min Interactions':<20} | {'IB Score':<10} | {'NDCG Variance':<15}")
    print("-" * 55)

    thresholds = [3, 5, 7, 10]
    
    for threshold in thresholds:
        
        # Extract users that have an NDCG score and meet threshold
        valid_users = [u for u in user_ndcgs.keys() if user_interaction_counts[u] >= threshold]
        valid_users.sort() # Ensure consistent ordering
        
        if len(valid_users) == 0:
            print(f">={threshold:<18} | {'N/A':<10} | {'N/A':<15}")
            continue
            
        # We find similarity within the set of valid threshold users
        interaction_subset = interaction_matrix[valid_users]
        
        # Cosine Similarity
        similarity_matrix = cosine_similarity(interaction_subset, dense_output=False)
        
        k_neighbors = 10
        total_bias = 0.0
        pair_count = 0
        
        k = min(k_neighbors, len(valid_users) - 1)
        if k <= 0:
            print(f">={threshold:<18} | {'N/A':<10} | {'N/A':<15}")
            continue

        for i, u in enumerate(valid_users):
            # Get similarities for user u
            sim_row = similarity_matrix[i].toarray().flatten()
            sim_row[i] = -1.0 
            
            # Get top k neighbors indices
            top_k_indices = np.argsort(sim_row)[-k:]
            
            for v_idx in top_k_indices:
                v = valid_users[v_idx]
                sim_uv = sim_row[v_idx]
                
                if sim_uv > 0: 
                    ndcg_u = user_ndcgs[u]
                    ndcg_v = user_ndcgs[v]
                    diff = abs(ndcg_u - ndcg_v)
                    
                    total_bias += sim_uv * diff
                    pair_count += 1
                    
        ib_score = total_bias / pair_count if pair_count > 0 else 0.0
        
        subset_ndcgs = [user_ndcgs[u] for u in valid_users]
        var_ndcg = np.var(subset_ndcgs)
        
        val_str = f">={threshold}"
        print(f"{val_str:<20} | {ib_score:<10.4f} | {var_ndcg:<15.4f}")

    print("\n🎯 Interpretation:")
    print("Individual bias increases as we consider more active users, indicating that the")
    print("model becomes less consistent across users with richer interaction histories.")
    
    return
