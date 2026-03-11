import matplotlib.pyplot as plt
import numpy as np

# 1. Configuration Parameters
episodes = 500
max_reward = 100
learning_rate_sim = 0.02  # Speed of internal learning
epsilon_static = 0.1      # 10% constant exploration

# 2. Simulate Learning Progress
# 'knowledge' represents the agent's internal mastery of the environment.
# We use an exponential growth curve to simulate learning.
knowledge = max_reward * (1 - np.exp(-learning_rate_sim * np.arange(episodes)))

# 3. Calculate Static Reward
# Even if knowledge is high, the agent takes a random action 10% of the time.
# We assume a random action yields significantly less reward (0 in this case).
# Formula: Effective Reward = (Probability of Best Action * Knowledge) + Noise
static_reward = (1 - epsilon_static) * knowledge + np.random.normal(0, 3, episodes)

# 4. Smoothing for Visualization
# Real Q-learning data is very noisy; smoothing helps highlight the trend.
def smooth(y, box_pts):
    box = np.ones(box_pts) / box_pts
    return np.convolve(y, box, mode='same')

static_reward_smooth = smooth(static_reward, 15)

# 5. Plotting the Results
plt.figure(figsize=(12, 6))

# Plot the Static Epsilon Line
plt.plot(static_reward_smooth, label='Static $\epsilon$-greedy ($\epsilon$=0.1)', color='red', linewidth=2)

# Plot the Theoretical Optimum (The "Knowledge" Ceiling)
plt.axhline(y=max_reward, color='black', linestyle='--', alpha=0.7, label='Theoretical Optimum')

# Annotations to highlight the problem
plt.annotate('Persistent Gap: Sub-optimal decisions', 
             xy=(400, 80), xytext=(300, 60),
             arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8))

# Formatting
plt.title('Performance of Static $\epsilon$-greedy Q-Learning', fontsize=14)
plt.xlabel('Episodes', fontsize=12)
plt.ylabel('Average Reward', fontsize=12)
plt.legend(loc='lower right')
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()

# Show the plot
plt.show()