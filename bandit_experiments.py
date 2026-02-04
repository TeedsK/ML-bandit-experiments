"""
Multi-Armed Bandit Experiments

Problem 1: Reproduce Figure 2.1 from Sutton and Barto (10-armed testbed)
Problem 2: Compare epsilon-greedy, Softmax, and UCB1 on 5-armed Bernoulli bandits
"""

import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)


# =============================================================================
# 10-Armed Testbed (Gaussian Bandits)
# =============================================================================

class GaussianBandit:
    """
    A k-armed bandit where each arm has a true value q*(a) sampled from N(0,1),
    and rewards are sampled from N(q*(a), 1).
    """
    def __init__(self, k=10):
        self.k = k
        # True action values sampled from N(0, 1)
        self.q_star = np.random.randn(k)
        self.optimal_action = np.argmax(self.q_star)

    def pull(self, action):
        """Return a reward sampled from N(q*(action), 1)"""
        return np.random.randn() + self.q_star[action]


def epsilon_greedy_action(Q, epsilon, k):
    """
    Select action using epsilon-greedy strategy.
    With probability epsilon, select random action.
    Otherwise, select greedy action (ties broken randomly).
    """
    if np.random.random() < epsilon:
        return np.random.randint(k)
    else:
        # Break ties randomly among max values
        max_val = np.max(Q)
        max_actions = np.where(Q == max_val)[0]
        return np.random.choice(max_actions)


def run_epsilon_greedy(bandit, epsilon, n_steps=1000):
    """
    Run epsilon-greedy algorithm on a bandit for n_steps.
    Returns arrays of rewards and whether optimal action was selected.
    """
    k = bandit.k
    Q = np.zeros(k)  # Estimated action values
    N = np.zeros(k)  # Number of times each action selected

    rewards = np.zeros(n_steps)
    optimal_actions = np.zeros(n_steps)

    for t in range(n_steps):
        # Select action
        action = epsilon_greedy_action(Q, epsilon, k)

        # Check if optimal
        optimal_actions[t] = 1 if action == bandit.optimal_action else 0

        # Get reward
        reward = bandit.pull(action)
        rewards[t] = reward

        # Update estimates (incremental sample average)
        N[action] += 1
        Q[action] += (reward - Q[action]) / N[action]

    return rewards, optimal_actions


def run_problem1(n_runs=500, n_steps=1000):
    """
    Reproduce Figure 2.1 from Sutton and Barto.
    Compare greedy, epsilon=0.1, and epsilon=0.01 on 10-armed testbed.
    """
    print("Running Problem 1: 10-Armed Testbed...")
    print(f"Number of runs: {n_runs}, Steps per run: {n_steps}")

    epsilons = [0, 0.01, 0.1]
    labels = ['ε = 0 (greedy)', 'ε = 0.01', 'ε = 0.1']
    colors = ['gray', 'blue', 'green']

    # Store results for each epsilon
    all_rewards = {eps: np.zeros((n_runs, n_steps)) for eps in epsilons}
    all_optimal = {eps: np.zeros((n_runs, n_steps)) for eps in epsilons}

    for run in range(n_runs):
        if (run + 1) % 100 == 0:
            print(f"  Run {run + 1}/{n_runs}")

        # Create a new bandit for this run
        bandit = GaussianBandit(k=10)

        for eps in epsilons:
            rewards, optimal = run_epsilon_greedy(bandit, eps, n_steps)
            all_rewards[eps][run] = rewards
            all_optimal[eps][run] = optimal

    # Compute averages
    avg_rewards = {eps: np.mean(all_rewards[eps], axis=0) for eps in epsilons}
    avg_optimal = {eps: np.mean(all_optimal[eps], axis=0) for eps in epsilons}

    # Create figure with two subplots (matching Sutton & Barto Figure 2.1 layout)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

    # Top plot: Average reward
    for eps, label, color in zip(epsilons, labels, colors):
        ax1.plot(avg_rewards[eps], label=label, color=color, alpha=0.8, linewidth=1)
    ax1.set_xlabel('Plays')
    ax1.set_ylabel('Average reward')
    ax1.set_title(f'10-Armed Testbed: Average Reward ({n_runs} runs)')
    ax1.legend(loc='lower right')
    ax1.set_xlim(0, n_steps)
    ax1.set_ylim(0, 1.6)
    ax1.grid(True, alpha=0.3)

    # Bottom plot: % Optimal action
    for eps, label, color in zip(epsilons, labels, colors):
        ax2.plot(avg_optimal[eps] * 100, label=label, color=color, alpha=0.8, linewidth=1)
    ax2.set_xlabel('Plays')
    ax2.set_ylabel('% Optimal action')
    ax2.set_title(f'10-Armed Testbed: % Optimal Action ({n_runs} runs)')
    ax2.legend(loc='lower right')
    ax2.set_xlim(0, n_steps)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('problem1_figure.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Problem 1 complete. Saved to problem1_figure.png")

    # Print final statistics
    print("\nFinal Statistics (at step 1000):")
    for eps, label in zip(epsilons, labels):
        print(f"  {label}:")
        print(f"    Average Reward: {avg_rewards[eps][-1]:.3f}")
        print(f"    % Optimal Action: {avg_optimal[eps][-1]*100:.1f}%")

    return avg_rewards, avg_optimal


# =============================================================================
# 5-Armed Bernoulli Bandit
# =============================================================================

class BernoulliBandit:
    """
    A k-armed Bernoulli bandit where each arm has probability p of giving
    reward +1 and probability 1-p of giving reward 0.
    """
    def __init__(self, k=5):
        self.k = k
        # Sample probabilities uniformly from [0, 1]
        self.probabilities = np.random.uniform(0, 1, k)
        self.optimal_action = np.argmax(self.probabilities)
        self.optimal_value = self.probabilities[self.optimal_action]

    def pull(self, action):
        """Return 1 with probability p[action], else 0"""
        return np.random.binomial(1, self.probabilities[action])


def softmax_action(Q, temperature):
    """
    Select action using Boltzmann/softmax distribution.
    P(a) = exp(Q(a)/tau) / sum(exp(Q(b)/tau))
    """
    # Numerical stability: subtract max
    Q_scaled = Q / temperature
    Q_scaled = Q_scaled - np.max(Q_scaled)
    exp_Q = np.exp(Q_scaled)
    probs = exp_Q / np.sum(exp_Q)
    return np.random.choice(len(Q), p=probs)


def ucb1_action(Q, N, t, c=2):
    """
    Select action using UCB1 algorithm.
    UCB(a) = Q(a) + c * sqrt(ln(t) / N(a))

    For unvisited actions, return the first unvisited one.
    """
    k = len(Q)

    # If any action not yet tried, try it
    unvisited = np.where(N == 0)[0]
    if len(unvisited) > 0:
        return unvisited[0]

    # UCB1 formula
    ucb_values = Q + c * np.sqrt(np.log(t) / N)
    return np.argmax(ucb_values)


def run_epsilon_greedy_bernoulli(bandit, epsilon, n_steps=1000):
    """Run epsilon-greedy on Bernoulli bandit."""
    k = bandit.k
    Q = np.zeros(k)
    N = np.zeros(k)

    rewards = np.zeros(n_steps)
    optimal_actions = np.zeros(n_steps)

    for t in range(n_steps):
        action = epsilon_greedy_action(Q, epsilon, k)
        optimal_actions[t] = 1 if action == bandit.optimal_action else 0

        reward = bandit.pull(action)
        rewards[t] = reward

        N[action] += 1
        Q[action] += (reward - Q[action]) / N[action]

    return rewards, optimal_actions


def run_softmax_bernoulli(bandit, temperature, n_steps=1000):
    """Run Boltzmann/softmax exploration on Bernoulli bandit."""
    k = bandit.k
    Q = np.zeros(k)
    N = np.zeros(k)

    rewards = np.zeros(n_steps)
    optimal_actions = np.zeros(n_steps)

    for t in range(n_steps):
        action = softmax_action(Q, temperature)
        optimal_actions[t] = 1 if action == bandit.optimal_action else 0

        reward = bandit.pull(action)
        rewards[t] = reward

        N[action] += 1
        Q[action] += (reward - Q[action]) / N[action]

    return rewards, optimal_actions


def run_ucb1_bernoulli(bandit, c=2, n_steps=1000):
    """Run UCB1 on Bernoulli bandit."""
    k = bandit.k
    Q = np.zeros(k)
    N = np.zeros(k)

    rewards = np.zeros(n_steps)
    optimal_actions = np.zeros(n_steps)

    for t in range(n_steps):
        action = ucb1_action(Q, N, t + 1, c)
        optimal_actions[t] = 1 if action == bandit.optimal_action else 0

        reward = bandit.pull(action)
        rewards[t] = reward

        N[action] += 1
        Q[action] += (reward - Q[action]) / N[action]

    return rewards, optimal_actions


def run_problem2(n_runs=100, n_steps=1000):
    """
    Run Problem 2: Compare epsilon-greedy, Softmax, and UCB1 on
    5-armed Bernoulli bandit.
    """
    print("\nRunning Problem 2: 5-Armed Bernoulli Bandit...")
    print(f"Number of runs: {n_runs}, Steps per run: {n_steps}")

    # Algorithm parameters
    epsilon = 0.1  # For epsilon-greedy
    temperature = 0.1  # For softmax (lower = more greedy)
    c = 2  # For UCB1 (exploration parameter)

    algorithms = ['ε-greedy (ε=0.1)', 'Softmax (τ=0.1)', 'UCB1 (c=2)']
    colors = ['blue', 'red', 'green']

    # Store results
    all_rewards = {alg: np.zeros((n_runs, n_steps)) for alg in algorithms}
    all_optimal = {alg: np.zeros((n_runs, n_steps)) for alg in algorithms}

    for run in range(n_runs):
        if (run + 1) % 20 == 0:
            print(f"  Run {run + 1}/{n_runs}")

        # Create a new bandit for this run
        bandit = BernoulliBandit(k=5)

        # Run each algorithm
        rewards, optimal = run_epsilon_greedy_bernoulli(bandit, epsilon, n_steps)
        all_rewards['ε-greedy (ε=0.1)'][run] = rewards
        all_optimal['ε-greedy (ε=0.1)'][run] = optimal

        rewards, optimal = run_softmax_bernoulli(bandit, temperature, n_steps)
        all_rewards['Softmax (τ=0.1)'][run] = rewards
        all_optimal['Softmax (τ=0.1)'][run] = optimal

        rewards, optimal = run_ucb1_bernoulli(bandit, c, n_steps)
        all_rewards['UCB1 (c=2)'][run] = rewards
        all_optimal['UCB1 (c=2)'][run] = optimal

    # Compute averages
    avg_rewards = {alg: np.mean(all_rewards[alg], axis=0) for alg in algorithms}
    avg_optimal = {alg: np.mean(all_optimal[alg], axis=0) for alg in algorithms}

    # Compute cumulative rewards
    cum_rewards = {alg: np.cumsum(avg_rewards[alg]) for alg in algorithms}

    # Create figure with three subplots
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))

    # Plot 1: Average reward per step
    for alg, color in zip(algorithms, colors):
        axes[0].plot(avg_rewards[alg], label=alg, color=color, alpha=0.8)
    axes[0].set_xlabel('Steps')
    axes[0].set_ylabel('Average Reward')
    axes[0].set_title(f'Average Reward per Step over {n_runs} Runs (5-Armed Bernoulli)')
    axes[0].legend()
    axes[0].set_xlim(0, n_steps)
    axes[0].grid(True, alpha=0.3)

    # Plot 2: % Optimal action
    for alg, color in zip(algorithms, colors):
        axes[1].plot(avg_optimal[alg] * 100, label=alg, color=color, alpha=0.8)
    axes[1].set_xlabel('Steps')
    axes[1].set_ylabel('% Optimal Action')
    axes[1].set_title(f'% Optimal Action Selected over {n_runs} Runs')
    axes[1].legend()
    axes[1].set_xlim(0, n_steps)
    axes[1].set_ylim(0, 100)
    axes[1].grid(True, alpha=0.3)

    # Plot 3: Cumulative reward
    for alg, color in zip(algorithms, colors):
        axes[2].plot(cum_rewards[alg], label=alg, color=color, alpha=0.8)
    axes[2].set_xlabel('Steps')
    axes[2].set_ylabel('Cumulative Reward')
    axes[2].set_title(f'Cumulative Reward over {n_runs} Runs')
    axes[2].legend()
    axes[2].set_xlim(0, n_steps)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('problem2_figure.png', dpi=150, bbox_inches='tight')
    plt.close()

    print("Problem 2 complete. Saved to problem2_figure.png")

    # Print final statistics
    print("\nFinal Statistics (at step 1000):")
    for alg in algorithms:
        print(f"  {alg}:")
        print(f"    Average Reward: {avg_rewards[alg][-1]:.3f}")
        print(f"    % Optimal Action: {avg_optimal[alg][-1]*100:.1f}%")
        print(f"    Cumulative Reward: {cum_rewards[alg][-1]:.1f}")

    return avg_rewards, avg_optimal, cum_rewards


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Multi-Armed Bandit Experiments")
    print("=" * 60)

    # Run Problem 1
    run_problem1(n_runs=500, n_steps=1000)

    # Run Problem 2
    run_problem2(n_runs=100, n_steps=1000)

    print("\n" + "=" * 60)
    print("All experiments complete!")
    print("=" * 60)
