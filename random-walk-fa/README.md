# Function Approximation — Random Walk Value Function Experiments

A comprehensive implementation of function approximation methods for reinforcement learning, featuring the 1000-state random walk environment and various value function approximation techniques. This project reproduces key experiments from Chapter 9 of Sutton & Barto's "Reinforcement Learning: An Introduction" comparing different function approximation approaches.

The notebooks read reference images from `book_images/` and save generated plots to `generated_images/`.

---

## Project structure

```
function_approximation/
├─ book_images/            # reference images used in notebooks (committed)
│  ├─ Figure_9_2.PNG
│  └─ ...
├─ generated_images/       # notebooks will write generated PNGs here
│  ├─ figure_9_2.png
│  └─ ...
├─ notebooks/              # Jupyter notebooks (run these to reproduce figures)
│  ├─ state_aggregation.ipynb
│  ├─ polynomials_vs_fourier.ipynb
│  ├─ tile_coding.ipynb
│  └─ bootstrapping.ipynb
├─ src/
│   └── random_walk.py          # core environment and function approximation classes
└── README.md                      
```

---

## Random Walk Environment

The 1000-state random walk is a classic RL testbed implemented in `random_walk.py`:

- **States**: 1000 non-terminal states (numbered 1-1000) plus 2 terminal states (0, 1001)
- **Start state**: State 500 (center)
- **Actions**: Random left/right moves with step sizes 1-100
- **Rewards**: -1 for left termination, +1 for right termination, 0 otherwise
- **True values**: Computed via dynamic programming for benchmarking

## Function Approximation Methods

The project implements several value function approximation approaches:

### 1. State Aggregation (`ValueFunction` class)
Groups states into fixed-size clusters, each with one parameter. Simple but effective coarse coding approach.

### 2. Polynomial Basis (`BasesValueFunction` class)
Uses polynomial features: `{1, s, s², s³, ...}` where `s` is the normalized state.

### 3. Fourier Basis (`BasesValueFunction` class)  
Uses Fourier cosine features: `{1, cos(πs), cos(2πs), cos(3πs), ...}` for better function approximation.

### 4. Tile Coding (`TilingsValueFunction` class)
Multiple offset tilings providing both generalization and discrimination. Each state activates one tile per tiling.

---

## How to run

Open any of the notebooks:

* `notebooks/state_aggregation.ipynb`
* `notebooks/polynomials_vs_fourier.ipynb` 
* `notebooks/tile_coding.ipynb`
* `notebooks/bootstrapping.ipynb`

Run all cells. The notebooks use `matplotlib.use('Agg')` and save figures to `../generated_images/*.png` (created automatically).

## Expected outputs & visualizations

Each notebook saves its figures into `generated_images/`. Descriptions below explain what each plot shows and which notebook produces it.

* `generated_images/figure_9_1.png` — State aggregation learning curves (from `notebooks/state_aggregation.ipynb`).

  This plot shows **value function approximation quality** over episodes using **state aggregation** with different numbers of groups.
  - The y-axis shows **RMSE** (root mean squared error) between estimated and true values
  - The x-axis shows **episode number**
  - Multiple curves compare different aggregation granularities (e.g., 10, 20, 100 groups)
  - Demonstrates the bias-variance tradeoff: fewer groups = more bias but less variance
  - Uses **gradient Monte Carlo** algorithm with appropriate step sizes
  
  <img src="generated_images/figure_9_1.png" width="70%">

* `generated_images/figure_9_2.png` — TD vs MC with bootstrapping (from `notebooks/bootstrapping.ipynb`).

  This figure contains **two panels** comparing temporal difference and Monte Carlo methods:
  - **Left panel**: Final value functions learned by semi-gradient TD(0) vs Monte Carlo using state aggregation (20 groups)
  - **Right panel**: Learning curves for n-step semi-gradient TD methods (n=1,2,4,8,16) showing RMSE over first 10 episodes
  - Demonstrates that TD methods converge to different (often worse) solutions than MC but learn faster
  - The right panel reproduces similar results to the tabular 19-state random walk (Figure 7.2)
  - Uses unweighted RMSE averaged over all states and episodes for comparison
  
  <img src="generated_images/figure_9_2.png" width="70%">

* `generated_images/figure_9_5.png` — Polynomial vs Fourier basis comparison (from `notebooks/polynomials_vs_fourier.ipynb`).

  This plot compares **learning performance** of polynomial and Fourier basis functions:
  - Y-axis shows **RMSE** (log scale recommended for large differences)
  - X-axis shows **episode number** 
  - Multiple curves show different orders (number of basis functions): typically 5, 10, 20
  - **Fourier basis** generally outperforms polynomial basis, especially with higher orders
  - Polynomial basis often shows instability and divergence with high orders
  - Both use **gradient Monte Carlo** with optimized step sizes
  - Demonstrates why Fourier features are preferred for online RL
  
  <img src="generated_images/figure_9_5.png" width="70%">

* `generated_images/figure_9_10.png` — Tile coding performance (from `notebooks/tile_coding.ipynb`).

  This plot demonstrates the **advantage of multiple offset tilings** over single tiling:
  - Y-axis shows **RMSE** after learning
  - X-axis shows **number of tilings** (1, 2, 4, 8, 16, 32)
  - Compares different tile widths (e.g., width = 50, 100, 200 states)
  - Shows that multiple offset tilings dramatically improve performance over single tiling
  - Demonstrates the power of **coarse coding** for function approximation
  - Uses **semi-gradient TD(0)** with step size adjusted for number of tilings
  - Multiple independent runs averaged for statistical reliability
  
  <img src="generated_images/figure_9_10.png" width="70%">

---

## Key Algorithms

The project implements two main learning algorithms:

### Gradient Monte Carlo
- Updates value function parameters using full episode returns
- Guaranteed convergence to global optimum for linear function approximation
- Slower learning but more stable

### Semi-gradient Temporal Difference  
- Updates using bootstrapped estimates (n-step returns)
- Faster learning but may converge to suboptimal solutions
- Includes n-step variants for different bias-variance tradeoffs

Both algorithms support all function approximation methods and include proper step-size handling for tile coding (divided by number of active tiles).

---

## Technical Notes

- **Step size tuning**: Critical for convergence, especially with polynomial features
- **State normalization**: Features use normalized states in [0,1] for numerical stability  
- **Tile coding offsets**: Systematic offsets ensure uniform coverage across state space
- **True value computation**: Uses dynamic programming iteration to convergence (< 1e-2 error)
- **Performance measurement**: RMSE between estimated and true values across all states