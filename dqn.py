from torch import nn
import torch
import torch.nn.functional as F
from collections import deque
import random
import gymnasium as gym
import numpy as np
import pandas as pd


RUN_NAME = "target"
N_EPISODES = 1500
TRAIN_EVERY = 4
TARGET_UPDATE = 1000
SAVE_EVERY = 50
BATCH_SIZE = 64
GAMMA = 0.99
LR = 5e-4
EPS_START = 1.0
EPS_END = 0.01
EPS_DECAY = 0.995




class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8,64),
            nn.ReLU(),
            nn.Linear(64,64),
            nn.ReLU(),
            nn.Linear(64,4)
        )

    def forward(self, state):
        return self.net(state)


memory = deque(maxlen=100_000)

def sample_batch(memory):
    batch = random.sample(memory, BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)
    return (
        torch.tensor(np.array(states), dtype=torch.float32),
        torch.tensor(actions),
        torch.tensor(rewards, dtype=torch.float32),
        torch.tensor(np.array(next_states), dtype=torch.float32),
        torch.tensor(dones, dtype=torch.float32)
    )



def act(q_net, state, epsilon):
    if random.random() < epsilon:
        return random.randrange(4)

    with torch.no_grad():
        state_tensor = torch.tensor(state, dtype=torch.float32)
        q_values = q_net(state_tensor)
        action = q_values.argmax().item()
        return action


def learn(q_net, target_net, optimizer, batch):
    states, actions, rewards, next_states, dones = batch
    all_q = q_net(states)
    q_values = all_q.gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        next_q = target_net(next_states).max(dim=1).values
        targets = (rewards + GAMMA * next_q * (1 - dones))
    
    loss = F.smooth_l1_loss(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

def train():
    net = QNetwork()
    target_net = QNetwork()
    target_net.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)

    env = gym.make("LunarLander-v3")

    all_rewards = []
    best_avg = -float("inf")

    epsilon = EPS_START
    total_steps = 0
    results = []

    for episode in range(N_EPISODES):
        state, info = env.reset()
        total_reward = 0

        for step in range(1000):
            action = act(net, state, epsilon)
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            memory.append((state, action, reward, next_state, done))
            if len(memory) >= BATCH_SIZE and step % TRAIN_EVERY == 0:
                loss = learn(net, target_net, optimizer, sample_batch(memory))
            state = next_state
            total_steps += 1
            if total_steps % TARGET_UPDATE == 0:
                target_net.load_state_dict(net.state_dict())
            if terminated or truncated:
                break

        epsilon = max(EPS_END, epsilon * EPS_DECAY)
        results.append((episode + 1, step + 1, total_reward))
        all_rewards.append(total_reward)
        if len(all_rewards) >= 100:
            avg = sum(all_rewards[-100:]) / 100
            if avg > best_avg:
                best_avg = avg
                torch.save(net.state_dict(), f"models/dqn_{RUN_NAME}_best.pt")
        if (episode + 1) % SAVE_EVERY == 0:
            torch.save(net.state_dict(), f"models/dqn_{RUN_NAME}_ep{episode + 1}.pt")

    df = pd.DataFrame(results, columns=["episode", "steps", "reward"])
    df.to_csv(f"logs/dqn_{RUN_NAME}_train.csv", index=False)
    torch.save(net.state_dict(), f"models/dqn_{RUN_NAME}.pt")


if __name__ == "__main__":
    train()
