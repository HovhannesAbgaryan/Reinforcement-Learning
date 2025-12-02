import numpy as np
import random
from multiprocessing import Pool
from src.tile_coding import IHT, tiles, tiles_numeric

# region Hyper-parameters

# All possible actions (order is important)
actions = dict(reverse=-1, zero=0, forward=1)
ACTIONS_VALUES = tuple(actions.values())

# Bounds for position
POSITION = dict(min=-1.2, max=0.5)

# Bounds for velocity
VELOCITY = dict(min=-0.07, max=0.07)

# Discount (denoted as 𝛾) is always 1.0 in these experiments
discount = 1.0

# Use optimistic initial value, so it's OK to set ε = 0
exploration_probability = 0

# Maximum steps per episode
step_limit = 5000

# endregion Hyper-parameters

# region Helpers

def step(position, velocity, action):
    """
    Take an action at state (position and velocity)
    :param position: Current position
    :param velocity: Current velocity
    :param action: Current action
    :return: New position, new velocity, reward (always -1)
    """
    new_velocity = velocity + 0.001 * action - 0.0025 * np.cos(3 * position)
    if new_velocity < VELOCITY["min"]:
        new_velocity = VELOCITY["min"]
    elif new_velocity > VELOCITY["max"]:
        new_velocity = VELOCITY["max"]

    new_position = position + new_velocity
    if new_position < POSITION["min"]:
        new_position = POSITION["min"]
    elif new_position > POSITION["max"]:
        new_position = POSITION["max"]

    reward = -1.0

    if new_position == POSITION["min"]:
        new_velocity = 0.0

    return new_position, new_velocity, reward

def get_action(position, velocity, value_function):
    """
    Get action at given state (position and velocity) based on ε-greedy policy and given VF
    :param position: Current position
    :param velocity: Current velocity
    :param value_function: VF
    :return: Action
    """
    if exploration_probability > 0 and random.random() < exploration_probability:
        return random.choice(ACTIONS_VALUES)

    v0 = value_function.value(position, velocity, ACTIONS_VALUES[0])
    v1 = value_function.value(position, velocity, ACTIONS_VALUES[1])
    v2 = value_function.value(position, velocity, ACTIONS_VALUES[2])

    if v0 >= v1 and v0 >= v2:
        return ACTIONS_VALUES[0]
    elif v1 >= v2:
        return ACTIONS_VALUES[1]
    else:
        return ACTIONS_VALUES[2]

# region Eligibility Traces

def accumulating_trace(trace, active_tiles, trace_decay):
    """
    Update rule for accumulating trace (Equation (12.5))
    """
    trace *= (discount * trace_decay)
    trace[active_tiles] += 1.0
    return trace

def dutch_trace(trace, active_tiles, trace_decay, step_size):
    """
    Update rule for Dutch trace (Equation (12.11))
    """
    coefficient = 1.0 - step_size * discount * trace_decay * np.sum(trace[active_tiles])
    trace *= (discount * trace_decay)
    trace[active_tiles] += coefficient
    return trace

def replacing_trace(trace, active_tiles, trace_decay):
    """
    Update rule for replacing trace (Equation (12.12))
    """
    n = len(trace)
    mask = np.zeros(n, dtype=bool)
    mask[active_tiles] = True
    trace[~mask] *= (discount * trace_decay)
    trace[mask] = 1.0
    return trace

def replacing_trace_with_clearing(trace, active_tiles, trace_decay, clearing_tiles):
    """
    Update rule for replacing trace with clearing ("clearing" means set all tiles corresponding to non-selected actions to 0)
    """
    n = len(trace)
    mask = np.zeros(n, dtype=bool)
    mask[active_tiles] = True
    trace[~mask] *= (discount * trace_decay)
    if len(clearing_tiles) > 0:
        trace[clearing_tiles] = 0.0
    trace[mask] = 1.0
    return trace

# endregion Eligibility Traces

class SARSA:
    """
    A wrapper class for SARSA(lambda)
    """
    def __init__(self, step_size, trace_decay, trace_update=accumulating_trace, num_of_tilings=8, max_size=2048, use_numeric_tiles=False):
        self.step_size = step_size / num_of_tilings
        self.trace_decay = trace_decay
        self.trace_update = trace_update
        self.num_of_tilings = num_of_tilings
        self.max_size = max_size
        self.hash_table = IHT(max_size)
        self.weights = np.zeros(max_size, dtype=np.float32)
        self.trace = np.zeros(max_size, dtype=np.float32)
        self.position_scale = self.num_of_tilings / (POSITION["max"] - POSITION["min"])
        self.velocity_scale = self.num_of_tilings / (VELOCITY["max"] - VELOCITY["min"])
        self.use_numeric_tiles = use_numeric_tiles

    def get_active_tiles(self, position, velocity, action):
        if self.use_numeric_tiles:
            return tiles_numeric(self.max_size, self.num_of_tilings, [self.position_scale * position, self.velocity_scale * velocity], [action])
        return tiles(iht_or_size=self.hash_table,
                     num_tilings=self.num_of_tilings,
                     floats=[self.position_scale * position, self.velocity_scale * velocity],
                     ints=[action])

    def value(self, position, velocity, action):
        if position == POSITION["max"]:
            return 0.0
        active_tiles = self.get_active_tiles(position, velocity, action)
        return float(np.sum(self.weights[active_tiles]))

    def learn(self, position, velocity, action, target):
        active_tiles = self.get_active_tiles(position, velocity, action)
        value_estimation = float(np.sum(self.weights[active_tiles]))
        TD_error = target - value_estimation

        if self.trace_update == accumulating_trace or self.trace_update == replacing_trace:
            self.trace_update(self.trace, active_tiles, self.trace_decay)
        elif self.trace_update == dutch_trace:
            self.trace_update(self.trace, active_tiles, self.trace_decay, self.step_size)
        elif self.trace_update == replacing_trace_with_clearing:
            clearing_tiles = []
            for act in ACTIONS_VALUES:
                if act != action:
                    clearing_tiles.extend(self.get_active_tiles(position, velocity, act))
            self.trace_update(self.trace, active_tiles, self.trace_decay, clearing_tiles)
        else:
            raise Exception("Unexpected Trace Type")

        self.weights += (self.step_size * TD_error * self.trace)

    def cost_to_go(self, position, velocity):
        v0 = self.value(position, velocity, ACTIONS_VALUES[0])
        v1 = self.value(position, velocity, ACTIONS_VALUES[1])
        v2 = self.value(position, velocity, ACTIONS_VALUES[2])
        return -max(v0, v1, v2)

# endregion Helpers

def play(evaluator):
    """
    Play for 1 episode based on given method evaluator
    :param evaluator: Given method
    :return: Total steps in this episode
    """
    current_position = random.uniform(-0.6, -0.4)
    current_velocity = 0.0
    current_action = get_action(current_position, current_velocity, evaluator)
    steps = 0

    while True:
        next_position, next_velocity, reward = step(current_position, current_velocity, current_action)
        next_action = get_action(next_position, next_velocity, evaluator)
        steps += 1

        target = reward + discount * evaluator.value(next_position, next_velocity, next_action)
        evaluator.learn(current_position, current_velocity, current_action, target)

        current_position = next_position
        current_velocity = next_velocity
        current_action = next_action

        if next_position == POSITION["max"]:
            break

        if steps >= step_limit:
            print(" - Step Limit Exceeded!")
            break

    return steps

def run_single_run(trace_decay, step_size, episodes, trace_update=replacing_trace, num_of_tilings=8, max_size=2048, use_numeric_tiles=False):
    evaluator = SARSA(step_size, trace_decay, trace_update, num_of_tilings=num_of_tilings, max_size=max_size, use_numeric_tiles=use_numeric_tiles)
    steps_per_episode = np.zeros(episodes, dtype=np.int32)
    for ep in range(episodes):
        steps_per_episode[ep] = play(evaluator)
    return steps_per_episode

def run_runs_in_parallel(trace_decay, step_size, runs, episodes, trace_update=replacing_trace, num_of_tilings=8, max_size=2048, use_numeric_tiles=False, n_workers=None):
    args = [(trace_decay, step_size, episodes, trace_update, num_of_tilings, max_size, use_numeric_tiles) for _ in range(runs)]
    with Pool(processes=n_workers) as pool:
        results = pool.starmap(_run_worker, args)
    return np.stack(results)

def _run_worker(trace_decay, step_size, episodes, trace_update, num_of_tilings, max_size, use_numeric_tiles):
    return run_single_run(trace_decay, step_size, episodes, trace_update, num_of_tilings, max_size, use_numeric_tiles)
