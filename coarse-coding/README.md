# Coarse Coding — Linear Function Approximation

A small project implementing coarse coding (linear function approximation with overlapping features) to learn a simple square wave function. This reproduces experiments demonstrating the fundamentals of function approximation in reinforcement learning, showing how a value function can be represented using linear combinations of basis functions and updated through gradient-based methods.
The notebook reads reference images from `book_images/` and saves generated plots to `generated_images/`.

---

## Project structure

```
coarse-coding/
├─ book_images/            # reference images used in notebooks (committed)
│  └─ Figure_9_8.PNG
├─ generated_images/       # notebooks will write generated PNGs here
│  └─ figure_9_8.png
├─ notebooks/              # Jupyter notebooks (run these to reproduce figures)
│  └─ square_wave.ipynb
└─ src/                    # source package
   ├─ __init__.py
   ├─ classes.py          # Interval and ValueFunction classes
   └─ square_wave.py      # main functions (square wave, sampling, approximation)
```

---

## How to run

Open `notebooks/square_wave.ipynb` and run the cells. The notebook uses `matplotlib.use('Agg')` and saves figures to `../generated_images/*.png` (they will be created automatically).

The notebook demonstrates:
- How the square wave function is defined (returns 1 for x ∈ (0.5, 1.5), 0 otherwise)
- Random sampling from the function domain [0, 2)
- Training a linear value function with overlapping features
- Convergence of the approximation to the true square wave

## Expected outputs & visualizations

The notebook saves its figure into `generated_images/`. Description below explains exactly what the plot shows and the parameters that produce it.

* `generated_images/figure_9_8.png` — Function approximation convergence (from `notebooks/square_wave.ipynb`).
  
  This plot shows the **learned function approximation** (solid line) overlaid with the **true square wave function** (dashed line or points) across the domain [0, 2).  
  - The x-axis represents the input space from 0 to 2.  
  - The y-axis shows the function output values (0 or 1 for the true function).  
  - The approximation is generated using coarse coding with overlapping rectangular features.  
  - Key parameters: `feature_width` (width of each feature), `num_of_features = 50`, `step_size = 0.2`, training over multiple iterations with random samples.  
  - The plot demonstrates how linear function approximation with overlapping features can learn to represent a discontinuous step function, showing both the approximation quality and any smoothing effects near the discontinuities.  
  Use this figure to understand how coarse coding handles sharp transitions and the trade-offs between feature width, number of features, and approximation accuracy.


  <img src="generated_images/figure_9_8.png" width="70%">

## Implementation Details

### Square Wave Function
The target function is a simple step function:
```
f(x) = 1 if 0.5 < x < 1.5
       0 otherwise
```
Domain: [0, 2)

### Value Function Approximation
- **Method**: Linear function approximation with overlapping rectangular features
- **Features**: 50 overlapping intervals (windows) across the domain [0, 2)
- **Weights**: One weight per feature, updated via gradient descent
- **Update Rule**: δ * α / |active_features| for each active feature

### Key Components

* **`Interval` class** — Represents a feature window with left/right bounds and containment checking.

* **`ValueFunction` class** — Implements linear function approximation:
  - `feature_width`: Width of each feature window
  - `num_of_features`: Number of overlapping features (default: 50)
  - `step_size`: Learning rate α (default: 0.2)
  - `get_active_features()`: Returns indices of features containing a given point
  - `value()`: Estimates function value as sum of active feature weights
  - `update()`: Updates weights of active features based on prediction error

* **`square_wave()`** — The target function to approximate.

* **`sample()`** — Generates random training samples from the domain.

* **`approximate()`** — Trains the value function using samples via gradient descent.

## Expected Learning Behavior

As the approximation progresses through training samples:

1. **Initial state**: All weights start at zero, so the function approximation is flat
2. **Learning phase**: Weights of features overlapping with the interval (0.5, 1.5) increase toward 1
3. **Convergence**: The approximation approaches the true square wave shape
4. **Generalization**: The learned function can predict values for unseen points in the domain

The overlapping features provide smooth transitions and better generalization compared to non-overlapping tile coding, though the square wave's sharp discontinuities present an interesting approximation challenge.

## Parameters

Key hyperparameters that affect learning:
- **`feature_width`**: Width of each feature window (affects overlap and resolution)
- **`step_size`**: Learning rate α (affects convergence speed and stability)  
- **`num_of_features`**: Number of features (affects approximation capacity)
- **`samples_number`**: Number of training samples per iteration

Use this project to understand how linear function approximation works in reinforcement learning contexts, particularly how overlapping features can represent complex functions through weighted combinations.