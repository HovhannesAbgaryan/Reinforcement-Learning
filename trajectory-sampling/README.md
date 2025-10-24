# Trajectory Sampling — Planning Distribution Comparison

A project implementing trajectory sampling experiments that compare uniform and on-policy distributions for planning in reinforcement learning. The implementation reproduces experiments showing how update distribution affects planning efficiency in randomly generated episodic tasks.

---

## Project structure

```
trajectory-sampling/
├─ book_images/            # reference images used in notebooks (committed)
│  ├─ Figure_8_8_1.PNG
│  └─ ...
├─ generated_images/       # notebooks will write generated PNGs here
│  ├─ figure_8_8_1000_states.png
│  ├─ figure_8_8_10000_states_b1.png
│  └─ ...
├─ notebooks/              # Jupyter notebooks (run these to reproduce figures)
│  └─ trajectory_sampling.ipynb
└─ src/                    # source package
   ├─ __init__.py
   └─ trajectory_sampling.py
```

---

## How to run

Open `notebooks/trajectory_sampling.ipynb`.

Run cells. The notebook uses `matplotlib.use('Agg')` and saves figures to `../generated_images/*.png` (they will be created automatically).

## Expected outputs & visualizations

Each notebook saves its figures into `generated_images/`. Descriptions below explain exactly what each plot shows and which parameters produce it.

* `generated_images/figure_8_8_1000_states.png` — Planning efficiency comparison across branching factors (from `notebooks/trajectory_sampling.ipynb`).
  
  This plot shows **value of start state under greedy policy** (y-axis) vs **computation time in expected updates** (x-axis) for two planning distributions across three branching factors `b = {1, 3, 10}`.
  - **Uniform sampling** (solid lines): Cycles through all state-action pairs systematically
  - **On-policy sampling** (dashed lines): Follows ε-greedy policy trajectories from start state  
  - Data are averaged over `30 sample tasks` with `1000 states`, `max_steps = 20000`, `termination_probability = 0.1`.
  - **Key result**: On-policy distribution shows faster initial planning but uniform sampling achieves better long-term performance.
  - **Branching factor effect**: The advantage of on-policy sampling in early stages is more pronounced and lasts longer with smaller branching factors (b=1 shows strongest effect, b=10 shows weakest).
  - At b=1, on-policy sampling maintains advantage for ~5000 updates before uniform overtakes; at b=10, crossover occurs much earlier (~2000 updates).

  <img src="generated_images/figure_8_8_1000_states.png" width="70%">

* `generated_images/figure_8_8_10000_states_b1.png` — Extended comparison with larger state space (from `notebooks/trajectory_sampling.ipynb`).

  This plot shows the same comparison but with `10,000 states` and only `branching factor b=1` to demonstrate how the distribution effect scales with problem complexity.
  - Same experimental setup but with 10x larger state space (`n_states = 10000`).
  - **Scaling effect**: The phenomenon not only persists but becomes more pronounced in larger environments.
  - On-policy sampling shows even stronger initial advantage, maintaining superiority for approximately 8000-10000 updates before uniform sampling overtakes.
  - **Long-term convergence**: Uniform sampling ultimately reaches higher asymptotic performance, demonstrating the importance of systematic coverage in large state spaces.
  - The extended initial period where on-policy excels suggests potential for hybrid approaches that switch strategies based on planning horizon.

  <img src="generated_images/figure_8_8_10000_states_b1.png" width="70%">

---

## Experiment Details

### Task Generation
- **States**: Randomly generated episodic tasks with specified number of non-terminal states
- **Actions**: 2 actions available from each state
- **Transitions**: Each state-action pair leads to `b` equally likely next states (branching factor)
- **Termination**: 10% probability of episode termination on any transition
- **Rewards**: Gaussian distributed with μ=0, σ=1

### Planning Methods
- **Uniform Sampling**: Systematic cycling through all state-action pairs with expected updates
- **On-Policy Sampling**: ε-greedy policy simulation (ε=0.1) starting from same state with expected updates

### Performance Evaluation
- Policy evaluation uses Monte Carlo estimation with 1000 runs
- Measures value of start state under current greedy policy
- Updates use one-step expected tabular updates: `Q(s,a) = (1-p_term) * E[R + max_a' Q(s',a')]`

---

## Key Findings

The experiments demonstrate important trade-offs in planning distribution:

1. **Short-term vs Long-term**: On-policy distribution provides faster initial learning but slower asymptotic performance
2. **Branching Factor Effect**: Lower branching factors amplify the distribution effect
3. **State Space Scaling**: The phenomenon persists and becomes more pronounced in larger state spaces

These results highlight the importance of considering update distribution in planning algorithms and suggest potential hybrid approaches for optimal performance across different planning horizons.
