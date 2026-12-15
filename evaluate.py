import torch
import gymnasium as gym
from dqn import QNetwork, act
import pandas as pd

MODEL_NAME = "dqn_target_best"
SEEDS = range(1000, 1100)

net = QNetwork()
net.load_state_dict(torch.load(f"models/{MODEL_NAME}.pt"))

env = gym.make("LunarLander-v3")
total_reward = 0

def play_episode(net, env, seed):
    state, info = env.reset(seed=seed)
    total_reward = 0
    for step in range(1000):
        action = act(net, state, epsilon=0.0)
        state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break
    return total_reward


scores = []
for seed in SEEDS:
    scores.append(play_episode(net, env, seed))

print("Snitt:", sum(scores) / len(scores))
print("Lyckade (>= 200):", sum(1 for s in scores if s >= 200), "av", len(scores))

pd.DataFrame({"seed": list(SEEDS), "reward": scores}).to_csv(f"logs/{MODEL_NAME}_eval.csv", index=False)