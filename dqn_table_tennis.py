import pygame
import random
import numpy as np
from collections import deque
import torch
import torch.nn as nn
import torch.optim as optim
import csv
import os

# Hyperparameters
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 400
PADDLE_WIDTH = 10
PADDLE_HEIGHT = 80
BALL_RADIUS = 10
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
FPS = 60
MAX_MEMORY = 5000
BATCH_SIZE = 64
GAMMA = 0.99
LR = 0.001

# Environment setup
class PongEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.ball_x = SCREEN_WIDTH // 2
        self.ball_y = SCREEN_HEIGHT // 2
        self.ball_vel_x = random.choice([-4, 4])
        self.ball_vel_y = random.choice([-4, 4])
        self.paddle1_y = SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.paddle2_y = SCREEN_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.done = False
        return self.get_state()

    def get_state(self):
        return np.array([
            self.ball_x / SCREEN_WIDTH,
            self.ball_y / SCREEN_HEIGHT,
            self.ball_vel_x / 5,
            self.ball_vel_y / 5,
            self.paddle1_y / SCREEN_HEIGHT,
            self.paddle2_y / SCREEN_HEIGHT
        ], dtype=np.float32)

    def step(self, action1, action2):
        # Actions: 0=stay, 1=up, 2=down
        if action1 == 1:
            self.paddle1_y -= 5
        elif action1 == 2:
            self.paddle1_y += 5
        if action2 == 1:
            self.paddle2_y -= 5
        elif action2 == 2:
            self.paddle2_y += 5

        self.paddle1_y = np.clip(self.paddle1_y, 0, SCREEN_HEIGHT - PADDLE_HEIGHT)
        self.paddle2_y = np.clip(self.paddle2_y, 0, SCREEN_HEIGHT - PADDLE_HEIGHT)

        self.ball_x += self.ball_vel_x
        self.ball_y += self.ball_vel_y

        if self.ball_y <= 0 or self.ball_y >= SCREEN_HEIGHT:
            self.ball_vel_y *= -1

        reward1 = reward2 = 0

        if self.ball_x <= PADDLE_WIDTH:
            if self.paddle1_y < self.ball_y < self.paddle1_y + PADDLE_HEIGHT:
                self.ball_vel_x *= -1
                reward1 = 1
            else:
                reward1 = -1
                reward2 = 1
                self.done = True
        elif self.ball_x >= SCREEN_WIDTH - PADDLE_WIDTH:
            if self.paddle2_y < self.ball_y < self.paddle2_y + PADDLE_HEIGHT:
                self.ball_vel_x *= -1
                reward2 = 1
            else:
                reward2 = -1
                reward1 = 1
                self.done = True

        return self.get_state(), reward1, reward2, self.done

# DQN model
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(6, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        return self.fc(x)

# Agent
class Agent:
    def __init__(self):
        self.model = DQN()
        self.target_model = DQN()
        self.target_model.load_state_dict(self.model.state_dict())
        self.memory = deque(maxlen=MAX_MEMORY)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.steps = 0

    def act(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randint(0, 2)
        state = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            return self.model(state).argmax().item()

    def remember(self, s, a, r, s_, done):
        self.memory.append((s, a, r, s_, done))

    def train(self):
        if len(self.memory) < BATCH_SIZE:
            return
        batch = random.sample(self.memory, BATCH_SIZE)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(next_states)
        dones = torch.BoolTensor(dones).unsqueeze(1)

        q_values = self.model(states).gather(1, actions)
        next_q = self.target_model(next_states).max(1)[0].unsqueeze(1)
        expected_q = rewards + GAMMA * next_q * (~dones)

        loss = nn.MSELoss()(q_values, expected_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.steps % 100 == 0:
            self.target_model.load_state_dict(self.model.state_dict())
        self.steps += 1

# Draw elements
def draw_game(screen, env, score1, score2):
    screen.fill(BLACK)
    pygame.draw.rect(screen, WHITE, (0, int(env.paddle1_y), PADDLE_WIDTH, PADDLE_HEIGHT))
    pygame.draw.rect(screen, WHITE, (SCREEN_WIDTH - PADDLE_WIDTH, int(env.paddle2_y), PADDLE_WIDTH, PADDLE_HEIGHT))
    pygame.draw.circle(screen, WHITE, (int(env.ball_x), int(env.ball_y)), BALL_RADIUS)
    font = pygame.font.SysFont(None, 36)
    score_text = font.render(f"Player 1: {score1}    Player 2: {score2}", True, WHITE)
    screen.blit(score_text, (SCREEN_WIDTH // 2 - 140, 20))
    pygame.display.flip()

# Training loop
def train_agents(display=False):
    env = PongEnv()
    agent1 = Agent()
    agent2 = Agent()

    if display:
        pygame.init()
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        clock = pygame.time.Clock()

    epsilon = 1.0
    epsilon_min = 0.05
    epsilon_decay = 0.995
    episodes = 500
    log_file = 'training_log.csv'

    with open(log_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Episode', 'Reward_Player1', 'Reward_Player2', 'Epsilon'])

        for ep in range(episodes):
            state = env.reset()
            done = False
            score1, score2 = 0, 0
            while not done:
                if display:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            pygame.quit()
                            return

                action1 = agent1.act(state, epsilon)
                action2 = agent2.act(state, epsilon)
                next_state, reward1, reward2, done = env.step(action1, action2)
                agent1.remember(state, action1, reward1, next_state, done)
                agent2.remember(state, action2, reward2, next_state, done)
                agent1.train()
                agent2.train()
                state = next_state
                score1 += reward1
                score2 += reward2

                if display:
                    draw_game(screen, env, score1, score2)
                    clock.tick(FPS)

            epsilon = max(epsilon * epsilon_decay, epsilon_min)
            writer.writerow([ep+1, score1, score2, round(epsilon, 3)])
            print(f"Episode {ep+1}: P1={score1}, P2={score2}, Epsilon={epsilon:.3f}")

    torch.save(agent1.model.state_dict(), "agent1.pth")
    torch.save(agent2.model.state_dict(), "agent2.pth")
    if display:
        pygame.quit()

# Evaluation Mode
def evaluate(display=True):
    env = PongEnv()
    agent1 = Agent()
    agent2 = Agent()
    agent1.model.load_state_dict(torch.load("agent1.pth"))
    agent2.model.load_state_dict(torch.load("agent2.pth"))

    if display:
        pygame.init()
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        clock = pygame.time.Clock()

    for _ in range(10):
        state = env.reset()
        done = False
        score1, score2 = 0, 0
        while not done:
            if display:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
            action1 = agent1.act(state)
            action2 = agent2.act(state)
            next_state, reward1, reward2, done = env.step(action1, action2)
            state = next_state
            score1 += reward1
            score2 += reward2

            if display:
                draw_game(screen, env, score1, score2)
                clock.tick(FPS)

        print(f"Evaluation Match: Player 1 = {score1}, Player 2 = {score2}")

    if display:
        pygame.quit()

# Human vs Agent mode (Human controls Player 1 with W/S keys)
def human_vs_agent(display=True):
    env = PongEnv()
    agent2 = Agent()
    agent2.model.load_state_dict(torch.load("agent2.pth"))

    if display:
        pygame.init()
        screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Human vs AI Pong")
        clock = pygame.time.Clock()

    state = env.reset()
    done = False
    score1, score2 = 0, 0

    while True:
        if display:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

        keys = pygame.key.get_pressed()
        # Human action for Player 1
        if keys[pygame.K_w]:
            action1 = 1  # move up
        elif keys[pygame.K_s]:
            action1 = 2  # move down
        else:
            action1 = 0  # stay

        # Agent action for Player 2
        action2 = agent2.act(state)

        next_state, reward1, reward2, done = env.step(action1, action2)
        state = next_state
        score1 += reward1
        score2 += reward2

        if display:
            draw_game(screen, env, score1, score2)
            clock.tick(FPS)

        if done:
            # Reset game after a point ends
            print(f"Round over: Human {score1} - AI {score2}")
            state = env.reset()
            done = False
            score1, score2 = 0, 0

# Main
if __name__ == "__main__":
    mode = input("Enter mode (train / eval / human): ").strip().lower()
    if mode == "train":
        train_agents(display=False)
    elif mode == "eval":
        evaluate(display=True)
    elif mode == "human":
        human_vs_agent(display=True)
    else:
        print("Invalid mode. Use 'train', 'eval', or 'human'.")
