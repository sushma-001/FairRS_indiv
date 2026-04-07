import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_ratings(path):
    ratings = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"]
    )
    return ratings

def load_users(path):
    users = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip"]
    )
    return users

def load_movies(path, item_mapping):
    movies = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["movie_id", "title", "genres"],
        encoding="latin-1"
    )

    item_category = {}
    for _, row in movies.iterrows():
        original_id = row["movie_id"]
        if original_id in item_mapping:
            new_id = item_mapping[original_id]
            genres = row["genres"].split("|")
            item_category[new_id] = genres

    return item_category

def convert_to_implicit(ratings):
    ratings = ratings[ratings["rating"] >= 4]
    ratings = ratings[["user_id", "item_id"]]
    return ratings

def encode_ids(ratings):
    user_mapping = {id: idx for idx, id in enumerate(ratings["user_id"].unique())}
    item_mapping = {id: idx for idx, id in enumerate(ratings["item_id"].unique())}

    ratings["user_id"] = ratings["user_id"].map(user_mapping)
    ratings["item_id"] = ratings["item_id"].map(item_mapping)

    return ratings, user_mapping, item_mapping

def get_user_age(users, user_mapping):
    age_dict = {}
    age_mapping = {1: 0, 18: 1, 25: 2, 35: 3, 45: 4, 50: 5, 56: 6}

    for original_id, new_id in user_mapping.items():
        age = users[users["user_id"] == original_id]["age"].values[0]
        age_dict[new_id] = age_mapping.get(age, 0)

    return age_dict

# def train_test_split_userwise(ratings, test_size=0.2):
#     train_list = []
#     test_list = []

#     grouped = ratings.groupby("user_id")

#     for user, group in grouped:
#         train, test = train_test_split(group, test_size=test_size)
#         train_list.append(train)
#         test_list.append(test)

#     train_df = pd.concat(train_list)
#     test_df = pd.concat(test_list)

#     return train_df, test_df

def train_val_test_split_userwise(ratings, test_size=0.2, val_size=0.1):

    train_list = []
    val_list = []
    test_list = []

    grouped = ratings.groupby("user_id")

    for user, group in grouped:

        if len(group) < 4:
            # skip users with < 3 interactions to allow at least 1 for each set
            continue

        test_size_user = max(1, int(len(group) * test_size))
        val_size_user = max(1, int(len(group) * val_size))

        test = group.sample(n=test_size_user, random_state=42)
        remaining = group.drop(test.index)
        
        val_size_user = min(val_size_user, len(remaining) - 1)
        
        if val_size_user == 0 and len(remaining) > 1:
            val_size_user = 1
            
        if len(remaining) <= 1:
             train_list.append(remaining)
             continue
            
        val = remaining.sample(n=val_size_user, random_state=42)
        train = remaining.drop(val.index)

        train_list.append(train)
        val_list.append(val)
        test_list.append(test)

    train_df = pd.concat(train_list)
    val_df = pd.concat(val_list)
    test_df = pd.concat(test_list)

    return train_df, val_df, test_df

# def train_test_split_userwise(ratings):

#     train_list = []
#     test_list = []

#     grouped = ratings.groupby("user_id")

#     for user, group in grouped:

#         if len(group) < 2:
#             continue

#         # Sort by timestamp if available
#         group = group.sort_values("item_id")

#         test = group.iloc[-1:]
#         train = group.iloc[:-1]

#         train_list.append(train)
#         test_list.append(test)

#     train_df = pd.concat(train_list)
#     test_df = pd.concat(test_list)

#     return train_df, test_df

def prepare_data():

    ratings = load_ratings("data/ml-1m/ratings.dat")
    users = load_users("data/ml-1m/users.dat")

    ratings = convert_to_implicit(ratings)

    ratings, user_mapping, item_mapping = encode_ids(ratings)

    age_dict = get_user_age(users, user_mapping)
    item_category = load_movies("data/ml-1m/movies.dat", item_mapping)

    train_df, val_df, test_df = train_val_test_split_userwise(ratings)

    num_users = len(user_mapping)
    num_items = len(item_mapping)

    train_interactions = list(zip(train_df["user_id"], train_df["item_id"]))
    val_interactions = list(zip(val_df["user_id"], val_df["item_id"]))
    test_interactions = list(zip(test_df["user_id"], test_df["item_id"]))

    return (
        train_interactions,
        val_interactions,
        test_interactions,
        age_dict,
        item_category,
        num_users,
        num_items
    )

