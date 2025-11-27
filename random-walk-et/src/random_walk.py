import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from numba import jit

matplotlib.use('Agg')

# Hyperparameters
NUM_STATES = 19
STATES = np.arange(1, NUM_STATES + 1)
START_STATE = 10
TERMINAL_STATES = [0, NUM_STATES + 1]
TRUE_VALUES = np.arange(-20, 22, 2) / 20.0
TRUE_VALUES[0] = TRUE_VALUES[NUM_STATES + 1] = 0.0

# Color mapping for different λ values
LAMBDA_COLORS = {
    0.0: 'red',
    0.4: 'lime',
    0.8: 'blue',
    0.9: 'black',
    0.95: 'pink',
    0.975: 'skyblue',
    0.99: 'violet',
    1: 'fuchsia',
}


class ValueFunction:
    """Base class for λ-based eligibility trace algorithms"""

    def __init__(self, lambda_param, learning_rate):
        self.lambda_param = lambda_param
        self.learning_rate = learning_rate
        self.weights = np.zeros(NUM_STATES + 2)

    def get_value(self, state):
        return self.weights[state]

    def initialize_episode(self):
        pass

    def update(self, state, reward):
        pass


class OfflineLambdaReturn(ValueFunction):
    """Off-line λ-return algorithm with optimized calculations"""

    def __init__(self, lambda_param, learning_rate):
        super().__init__(lambda_param, learning_rate)
        self.lambda_truncate = 1e-3

    def calculate_n_step_return(self, n_steps, time_idx):
        """Calculate n-step return from given time step"""
        end_time = min(time_idx + n_steps, self.episode_length)
        n_step_return = self.get_value(self.trajectory[end_time])

        if end_time == self.episode_length:
            n_step_return += self.terminal_reward

        return n_step_return

    def calculate_lambda_return(self, time_idx):
        """Calculate λ-return from given time step"""
        lambda_return = 0.0
        lambda_power = 1.0

        for n in range(1, self.episode_length - time_idx):
            lambda_return += lambda_power * self.calculate_n_step_return(n, time_idx)
            lambda_power *= self.lambda_param

            if lambda_power < self.lambda_truncate:
                break

        lambda_return *= (1 - self.lambda_param)

        if lambda_power >= self.lambda_truncate:
            lambda_return += lambda_power * self.terminal_reward

        return lambda_return

    def offline_update(self):
        """Perform batch update at episode end"""
        for t in range(self.episode_length):
            state = self.trajectory[t]
            target = self.calculate_lambda_return(t)
            self.weights[state] += self.learning_rate * (target - self.get_value(state))

    def initialize_episode(self):
        self.trajectory = [START_STATE]
        self.terminal_reward = 0.0

    def update(self, state, reward):
        self.trajectory.append(state)

        if state in TERMINAL_STATES:
            self.terminal_reward = reward
            self.episode_length = len(self.trajectory) - 1
            self.offline_update()


class TDLambda(ValueFunction):
    """TD(λ) algorithm with accumulating traces"""

    def __init__(self, lambda_param, learning_rate):
        super().__init__(lambda_param, learning_rate)
        self.eligibility_trace = np.zeros(NUM_STATES + 2)
        self.prev_state = START_STATE

    def initialize_episode(self):
        self.eligibility_trace.fill(0)
        self.prev_state = START_STATE

    def update(self, current_state, reward):
        # Update eligibility trace
        self.eligibility_trace *= self.lambda_param
        self.eligibility_trace[self.prev_state] += 1

        # Calculate TD error
        td_error = reward + self.get_value(current_state) - self.get_value(self.prev_state)

        # Update weights using vectorized operation
        self.weights += self.learning_rate * td_error * self.eligibility_trace

        self.prev_state = current_state


class TrueTDLambda(ValueFunction):
    """True online TD(λ) algorithm with dutch traces"""

    def __init__(self, lambda_param, learning_rate):
        super().__init__(lambda_param, learning_rate)
        self.eligibility_trace = np.zeros(NUM_STATES + 2)
        self.prev_state = START_STATE
        self.prev_value = 0.0

    def initialize_episode(self):
        self.eligibility_trace.fill(0)
        self.prev_state = START_STATE
        self.prev_value = 0.0

    def update(self, current_state, reward):
        prev_state_value = self.get_value(self.prev_state)
        current_state_value = self.get_value(current_state)

        # Update dutch trace
        self.eligibility_trace *= self.lambda_param
        trace_update = 1 - self.learning_rate * self.lambda_param * self.eligibility_trace[self.prev_state]
        self.eligibility_trace[self.prev_state] += trace_update

        # Calculate TD error
        td_error = reward + current_state_value - prev_state_value

        # Update weights
        self.weights += self.learning_rate * (td_error + prev_state_value - self.prev_value) * self.eligibility_trace
        self.weights[self.prev_state] -= self.learning_rate * (prev_state_value - self.prev_value)

        self.prev_value = current_state_value
        self.prev_state = current_state


@jit(nopython=True)
def run_episode_fast(start_state, terminal_states):
    """Optimized episode generation using numba"""
    trajectory = [start_state]
    rewards = [0]
    state = start_state

    while state not in terminal_states:
        action = np.random.choice(np.array([-1, 1]))
        next_state = state + action

        if next_state == terminal_states[0]:
            reward = -1
        elif next_state == terminal_states[1]:
            reward = 1
        else:
            reward = 0

        trajectory.append(next_state)
        rewards.append(reward)
        state = next_state

    return trajectory, rewards


def run_random_walk(value_func):
    """Execute one episode of 19-state random walk"""
    value_func.initialize_episode()
    state = START_STATE

    while state not in TERMINAL_STATES:
        action = np.random.choice([-1, 1])
        next_state = state + action

        if next_state == 0:
            reward = -1
        elif next_state == NUM_STATES + 1:
            reward = 1
        else:
            reward = 0

        value_func.update(next_state, reward)
        state = next_state


def parameter_sweep(value_func_class, num_runs, lambda_values, step_size_arrays, plot_title):
    """
    Run parameter sweep and generate performance plot

    Args:
        value_func_class: Value function class to instantiate
        num_runs: Number of independent runs for averaging
        lambda_values: Array of λ parameters to test
        step_size_arrays: Array of step sizes for each λ
        plot_title: Title for the plot
    """
    num_episodes = 10

    # Preallocate error arrays
    rmse_results = [np.zeros(len(step_sizes)) for step_sizes in step_size_arrays]

    for run_idx in tqdm(range(num_runs)):
        for lambda_idx, lambda_val in enumerate(lambda_values):
            for alpha_idx, alpha_val in enumerate(step_size_arrays[lambda_idx]):
                # Create value function instance
                value_func = value_func_class(lambda_val, alpha_val)

                for episode_idx in range(num_episodes):
                    run_random_walk(value_func)

                    # Calculate RMSE efficiently using vectorized operations
                    estimated_values = np.array([value_func.get_value(s) for s in STATES])
                    rmse = np.sqrt(np.mean((estimated_values - TRUE_VALUES[1:-1]) ** 2))
                    rmse_results[lambda_idx][alpha_idx] += rmse

    # Average over runs and episodes
    for rmse_array in rmse_results:
        rmse_array /= (num_episodes * num_runs)

    # Create plot with extracted colors
    plt.figure(figsize=(10, 6))
    for idx, lambda_val in enumerate(lambda_values):
        color = LAMBDA_COLORS.get(lambda_val, None)
        plt.plot(step_size_arrays[idx], rmse_results[idx],
                 label=fr"$\lambda = {lambda_val}$",
                 color=color, linewidth=2)

    plt.title(plot_title, fontsize=14)
    plt.xlabel(r"$\alpha$", fontsize=12)
    plt.ylabel(f"RMS error at the end of the episode\nover the first {num_episodes} episodes",
               fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()


# Example usage function
def run_comparison():
    """Run comparison between TD(λ) and offline λ-return"""
    lambda_vals = [0.0, 0.4, 0.8, 0.9, 0.95, 0.975, 0.99, 1.0]
    step_sizes = [np.linspace(0, 1, 20) for _ in lambda_vals]

    # TD(λ) comparison
    parameter_sweep(TDLambda, runs=50, lambda_values=lambda_vals,
                    step_size_arrays=step_sizes, plot_title="TD(λ)")
    plt.savefig('td_lambda_results.png', dpi=150)
    plt.close()

    # Offline λ-return comparison
    parameter_sweep(OfflineLambdaReturn, runs=50, lambda_values=lambda_vals,
                    step_size_arrays=step_sizes, plot_title="Off-line λ-return algorithm")
    plt.savefig('offline_lambda_results.png', dpi=150)
    plt.close()