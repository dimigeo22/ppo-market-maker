import gym
import numpy as np
import math
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal
from collections import deque
from torch.distributions import Normal
import logging

# Create a logger specific to this file
logger = logging.getLogger("TrainingLogger")
logger.setLevel(logging.INFO)

# Create a file handler for this logger
file_handler = logging.FileHandler("training_debug.log", mode="w")
file_handler.setLevel(logging.INFO)

# Create and set a formatter
formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
file_handler.setFormatter(formatter)

# Add the handler to the logger
logger.addHandler(file_handler)

# Prevent propagation to the root logger
logger.propagate = False

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_size=64, action_range=500):  # <-- Modified line
        super(ActorCritic, self).__init__()

        self.action_range = action_range  # <-- Added line

        # actor
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_dim),
            # No activation here; we'll apply tanh later
        )

        # critic
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

        self.saved_actions = []
        self.rewards = []

        self.log_std = nn.Parameter(torch.full((action_dim,), -0.5))

    def forward(self, state):
        action_mean = self.actor(state)
        state_values = self.critic(state)
        return action_mean, state_values

    def act(self, state, memory=None):
        state = torch.from_numpy(state).float().to(device)
        action_mean, state_values = self(state)
        
        action_mean = torch.tanh(action_mean) * self.action_range  # <-- Modified line

        std = torch.exp(self.log_std)
        cov_mat = torch.diag(std.pow(2))
        dist = MultivariateNormal(action_mean, cov_mat)

        action = dist.sample()
        action_logprob = dist.log_prob(action)

        if memory is not None:
            memory.states.append(state)
            memory.actions.append(action)
            memory.logprobs.append(action_logprob)
            memory.values.append(state_values)

        return action.detach().cpu().numpy()

class PPO:
    def __init__(self, state_dim, action_dim, hidden_size, lr, betas, gamma, K_epochs, eps_clip,
                 ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5, action_range=500):  # <-- Modified line
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm

        self.policy = ActorCritic(state_dim, action_dim, hidden_size, action_range).to(device)  # <-- Modified line
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, betas=betas)

        self.MseLoss = nn.MSELoss()

    def select_action(self, state, memory):
        state = torch.FloatTensor(state.reshape(1, -1)).to(device)
        return self.policy.act(state, memory)

    def update(self, memory):
        rewards = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(memory.rewards), reversed(memory.is_terminals)):
            if is_terminal:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            rewards.insert(0, discounted_reward)

        rewards = torch.tensor(rewards).to(device).detach()
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)
        rewards = rewards.float()

        old_states = torch.stack(memory.states).to(device).detach()
        old_actions = torch.stack(memory.actions).to(device).detach()
        old_logprobs = torch.stack(memory.logprobs).to(device).detach()
        old_values = torch.stack(memory.values).to(device).detach()

        for _ in range(self.K_epochs):
            action_mean, state_values = self.policy(old_states)
            
            action_mean = torch.tanh(action_mean) * self.policy.action_range  # <-- Modified line

            std = torch.exp(self.policy.log_std)
            cov_mat = torch.diag(std.pow(2))
            dist = MultivariateNormal(action_mean, cov_mat)

            new_logprobs = dist.log_prob(old_actions)
            dist_entropy = dist.entropy().mean()
            state_values = torch.squeeze(state_values)

            ratios = torch.exp(new_logprobs - old_logprobs.detach())
            advantages = rewards - old_values.detach()
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + self.vf_coef * self.MseLoss(state_values, rewards) - self.ent_coef * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

class Memory:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.values = []
        self.rewards = []
        self.is_terminals = []

    def clear_memory(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.values[:]
        del self.rewards[:]
        del self.is_terminals[:]

# Training PPO agent
def train_ppo(ppo, env, n_episodes=4000, max_t=1000, gae_lambda=0.95):
    memory = Memory()
    timestep = 0
    update_timestep = 2048
    scores = []
    scores_window = deque(maxlen=100)
    best_average_score = -np.inf
    for i_episode in range(1, n_episodes + 1):
        state = env.reset()
        score = 0
        logger.info(f"1) RESET {i_episode}")
        logger.info(f"2) State: {state}")
        for t in range(max_t):
            timestep += 1
            action = ppo.policy.act(state, memory)
            next_state, reward, done, info = env.step(action)
            # Log state, action, reward, and info
            logger.info(f"3) Episode {i_episode}, Step {t}")
            logger.info(f"4) State: {state}, Action: {action}, Reward: {reward}, Done: {done}")
            logger.info(f"5) Info: {info}")

            memory.rewards.append(reward)
            memory.is_terminals.append(done)
            score += reward
            state = next_state
            if done:
                break

            logger.info(f"6) Episode {i_episode} Total Reward: {score}")

            if timestep % update_timestep == 0:
                ppo.update(memory)

                memory.clear_memory()
                timestep = 0

        scores_window.append(score)
        scores.append(score)
        average_score = np.mean(scores_window)

        print('\rEpisode {}\tAverage Score: {:.2f}'.format(i_episode, average_score), end="")
        if i_episode % 1000 == 0:
            print('\rEpisode {}\tAverage Score: {:.2f}'.format(i_episode, average_score))

        if average_score > best_average_score:
            best_average_score = average_score
            torch.save(ppo.policy.state_dict(), 'Trained_models/PPO_testing.pth')

    env.close()
    return scores