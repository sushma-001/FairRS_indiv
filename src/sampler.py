import random
import numpy as np

class BPRSampler:

    def __init__(self, interactions, num_items, age_dict=None):
        self.interactions = interactions
        self.num_items = num_items
        self.age_dict = age_dict

        self.user_pos = {}

        for u, i in interactions:
            self.user_pos.setdefault(u, set()).add(i)

        self.users = list(self.user_pos.keys())
        
        if self.age_dict is not None:
            self.age_groups = {i: [] for i in range(7)}
            for u in self.users:
                if u in self.age_dict:
                    self.age_groups[self.age_dict[u]].append(u)

    def sample(self, batch_size):

        if self.age_dict is not None:
            users = []
            per_group = batch_size // 7
            for i in range(7):
                g_users = self.age_groups[i]
                if len(g_users) == 0:
                    continue
                # sample with replacement if group is smaller than needed
                if len(g_users) < per_group:
                    sampled = random.choices(g_users, k=per_group)
                else:
                    sampled = random.sample(g_users, per_group)
                users.extend(sampled)
            
            remainder = batch_size - len(users)
            if remainder > 0:
                users.extend(random.choices(self.users, k=remainder))
            
            random.shuffle(users)
        else:
            users = random.choices(self.users, k=batch_size) # use choices as sample might fail if batch_size > len(users)

        pos_items = []
        neg_items = []

        for u in users:
            pos = random.choice(list(self.user_pos[u]))

            while True:
                neg = random.randint(0, self.num_items - 1)
                if neg not in self.user_pos[u]:
                    break

            pos_items.append(pos)
            neg_items.append(neg)

        return (
            np.array(users),
            np.array(pos_items),
            np.array(neg_items)
        )