# Mäter checkpoints från båda körningarna (episod 1000-1500) på samma 100 landningar,
# för att jämföra hur stabil träningen var utan och med target-nätverk.
import torch
import gymnasium as gym
import pandas as pd
from dqn import QNetwork, act

RUNS = {"utan target_net": "ep1500", "med target_net": "target"}
SEEDS = range(0, 100)

env = gym.make("LunarLander-v3")
rows = []
for label, run in RUNS.items():
    for episode in range(1000, 1501, 50):
        net = QNetwork()
        net.load_state_dict(torch.load(f"models/dqn_{run}_ep{episode}.pt"))
        scores = []
        for seed in SEEDS:
            state, info = env.reset(seed=seed)
            total_reward = 0
            for step in range(1000):
                state, reward, terminated, truncated, info = env.step(act(net, state, epsilon=0.0))
                total_reward += reward
                if terminated or truncated:
                    break
            scores.append(total_reward)
        rows.append((label, episode, sum(scores) / len(scores), sum(s >= 200 for s in scores)))
        print(rows[-1])

pd.DataFrame(rows, columns=["run", "episode", "mean_reward", "successes"]).to_csv("logs/checkpoints_eval.csv", index=False)
