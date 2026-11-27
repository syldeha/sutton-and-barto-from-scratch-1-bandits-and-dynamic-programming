"""
Sutton and Barto from Scratch 1: Bandits and Dynamic Programming

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - create_bandit_testbed
def create_bandit_testbed(k, seed, mean=0.0, std=1.0):
    # TODO: Build a k-armed bandit testbed with seeded normal true values.
    np.random.seed(seed)

    policy = np.random.normal(mean, std, size =k)

    return policy

# Step 2 - pull_arm
def pull_arm(true_values, action, rng):
    """Pull one arm and return reward = true value + unit-normal noise.

    Args:
        true_values (np.ndarray): Shape (k,) true mean reward of each arm.
        action (int): Index of the arm to pull.
        rng (np.random.Generator): Seeded random generator for the noise.

    Returns:
        float: Stochastic reward for this pull.
    """
    # TODO: Return the arm's true value plus unit-normal noise from rng
    # np.random.seed(seed)
    # k = true_values[action].shape[0]
    
    return true_values[action] + rng.normal(0, 1)

# Step 3 - sample_average_update
def sample_average_update(q_values, action_counts, action, reward):
    # TODO: Update an action-value estimate incrementally from one new reward...
    

    q = q_values.copy()
    counts = action_counts.copy()

    counts[action]+=1
    n = counts[action]

    q[action] +=(reward-q[action])/n

    return q , counts

# Step 4 - epsilon_greedy_action
def epsilon_greedy_action(q_values, epsilon, rng):
    # TODO: Choose an action epsilon-greedily from the current value estimates.
    values = rng.random()
    k = len(q_values)

    if values<epsilon : 
        action = int(rng.integers(0,k))
    else: 
        action = np.argmax(q_values)


    return action

# Step 5 - run_bandit_episode
def run_bandit_episode(true_values, n_steps, epsilon, rng):
    """Run one bandit episode with epsilon-greedy selection and sample-average updates.

    Args:
        true_values (np.ndarray): Shape (k,) true mean reward of each arm.
        n_steps (int): Number of pulls in the episode.
        epsilon (float): Exploration probability for epsilon-greedy.
        rng (np.random.Generator): Seeded random generator.

    Returns:
        tuple: (rewards, actions) with shapes (n_steps,) and (n_steps,) of ints.
    """
    # TODO: Run one episode and return the rewards and actions sequences
    k = len(true_values)
    q_values = np.zeros(k)
    action_counts = np.zeros(k, dtype=int)

    rewards = np.zeros(n_steps)
    actions = np.zeros(n_steps, dtype=int)
    for t in range(n_steps) : 
        action = epsilon_greedy_action(q_values, epsilon, rng)
        reward = pull_arm(true_values,action,rng)
        q_values, action_counts = sample_average_update(q_values, action_counts,action,reward)
        rewards[t]=reward
        actions[t] = action

    
    return rewards, actions

# Step 6 - track_rewards_and_optimal_actions
def track_rewards_and_optimal_actions(true_values, n_steps, epsilon, rng):
    """Run one episode tracking rewards and optimal-arm choices.

    Args:
        true_values (np.ndarray): Shape (k,) true mean reward of each arm.
        n_steps (int): Number of pulls in the episode.
        epsilon (float): Exploration probability for epsilon-greedy.
        rng (np.random.Generator): Seeded random generator.

    Returns:
        tuple: (rewards, optimal_flags) each shape (n_steps,).
            optimal_flags entries are 0.0 or 1.0 floats.
    """
    # TODO: return per-step rewards and 0/1 optimal-arm flags
    rewards , actions = run_bandit_episode(true_values, n_steps, epsilon,rng)

    optimal_action = np.argmax(true_values)
    optimal_flags = (optimal_action==actions).astype(float)

    return rewards, optimal_flags

# Step 7 - average_bandit_curves
def average_bandit_curves(k, n_runs, n_steps, epsilon, seed):
    # TODO: Average reward and optimal-action curves over many independent bandit runs.
    
    
    
    avg_rewards = np.zeros(n_steps, dtype=float)
    avg_optimal_flag = np.zeros(n_steps, dtype=float)
    for n in range(n_runs) :
        true_values = create_bandit_testbed(k,seed+n)
        rng = np.random.default_rng(seed + n)
 
        rewards, optimal_flag = track_rewards_and_optimal_actions(true_values,n_steps,epsilon,rng)
        avg_rewards+=rewards
        avg_optimal_flag+=optimal_flag


    

    return avg_rewards/n_runs, avg_optimal_flag/n_runs

# Step 8 - apply_random_walk_drift (not yet solved)
# TODO: implement

# Step 9 - constant_step_size_update (not yet solved)
# TODO: implement

# Step 10 - optimistic_initialization (not yet solved)
# TODO: implement

# Step 11 - ucb_action_select (not yet solved)
# TODO: implement

# Step 12 - gradient_bandit_update (not yet solved)
# TODO: implement

# Step 13 - bandit_parameter_study (not yet solved)
# TODO: implement

# Step 14 - build_gridworld_mdp
def build_gridworld_mdp():
    # TODO: Build the book's small gridworld MDP as a dynamics table...
    n_states = 16 
    n_actions = 4


    P = [[[] for i in range(4)] for j in range(16)]
    directions = [(-1,0), (0,1) , (1,0) , (0,-1)]

    for s in range(n_states) : 
        for a in range(n_actions) :
            x, y = divmod(s,4)
            if s in (0, 15) : 
                P[s][a].append((1.0,s,0.0))
                continue
            dx , dy = directions[a]
            nx, ny = x+dx, y+dy 
            nx = min(max(0,nx),3)
            ny = min(max(0,ny),3)
            n_state = nx*4+ny

            P[s][a].append((1.0,n_state,-1.0))


    return {
        "n_states": n_states,
        "n_actions": n_actions,
        "P": P
    }

# Step 15 - iterative_policy_evaluation (not yet solved)
# TODO: implement

# Step 16 - greedy_policy_improvement (not yet solved)
# TODO: implement

# Step 17 - policy_iteration (not yet solved)
# TODO: implement

# Step 18 - value_iteration (not yet solved)
# TODO: implement

# Step 19 - build_gambler_mdp (not yet solved)
# TODO: implement

# Step 20 - gambler_value_iteration (not yet solved)
# TODO: implement

# Step 21 - extract_optimal_stakes (not yet solved)
# TODO: implement

