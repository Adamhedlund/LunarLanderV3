import random

import gymnasium as gym
import pandas as pd

from dqn import QNetwork, act

SEEDS = range(1000, 1100)  # samma starter som evaluate.py

random.seed(0)  # så att slumpagentens poäng blir densamma varje gång
net = QNetwork()  # otränat, används aldrig eftersom epsilon=1.0 betyder 100 % slump
env = gym.make("LunarLander-v3")

scores = []
for seed in SEEDS:
    state, info = env.reset(seed=seed)
    total_reward = 0
    for step in range(1000):
        action = act(net, state, epsilon=1.0)
        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    scores.append(total_reward)

print("Snitt:", sum(scores) / len(scores))
print("Lyckade (>= 200):", sum(1 for s in scores if s >= 200), "av", len(scores))

pd.DataFrame({"seed": list(SEEDS), "reward": scores}).to_csv("logs/random_eval.csv", index=False)
