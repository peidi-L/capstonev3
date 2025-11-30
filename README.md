# An Investigation on the Impact of Geometries and Metrics in Latent Space Network Models

**Author**: Peidi Li

## Visualization

![LSM Geometry Comparison](assets/lsm_visualization.png)

The visualization shows learned node embeddings for all 5 geometries with sample friend (green) and foe (red) edges. Manhattan (L1) achieved the best performance, while Hyperbolic geometry shows interesting hierarchical structure. Spherical geometry failed to capture the network structure effectively.

## Description
This project compares how different geometric spaces (Euclidean, Spherical, Hyperbolic) and distance metrics (L1, L2, L∞) affect Latent Space Models for signed social networks. To be tested on 1000 nodes from Slashdot: https://snap.stanford.edu/data/soc-sign-Slashdot090221.html

The second set of codes is a full research pipeline to train and evaluate Balanced Inner-Product Models (BIPM) for signed social networks, specifically following the framework in Tang & Zhu (2024).

## TL;DR
This project compares how different geometric spaces (Euclidean, Spherical, Hyperbolic) and distance metrics (L1, L2, L∞) affect Latent Space Models for signed social networks. Tested on 1000 nodes from Slashdot, **Manhattan distance performed best (AUC: 0.683)** while **Spherical geometry surprisingly failed (AUC: 0.498)**, rejecting the hypothesis that antipodal positions best capture antagonism. The code is straightforward and designed for academic research.

## Overview
This project implements and compares different geometries and distance metrics for Latent Space Models (LSM) applied to signed social networks (networks with both friend and foe relationships).

## Dataset
- **Source**: Slashdot Zoo signed social network (February 21, 2009)
- **Full dataset**: 82,144 nodes, 549,202 edges
- **Working subset**: Top 500 most active nodes (~20k edges) for computational efficiency
- **Signs**: +1 (friend), -1 (foe)

## Models Compared

### Euclidean Space with Different Distance Metrics:
1. **Euclidean (L2)**: Standard straight-line distance
2. **Manhattan (L1)**: City-block distance (sum of absolute differences)
3. **Chebyshev (L∞)**: Maximum coordinate difference

### Non-Euclidean Geometries:
4. **Spherical**: Great circle distance on a sphere
5. **Hyperbolic**: Poincaré disk model distance

## How It Works

The signed LSM assumes:
- Each user has a position in a latent (hidden) space
- The probability of a link depends on the distance between users:
  - **Friend link**: `log(P(+1)/P(0)) = α_pos - distance(i,j)`
  - **Foe link**: `log(P(-1)/P(0)) = α_neg + distance(i,j)`
  
Key insight: **Foes are more likely when distance is LARGE** (opposite of friends)

## Hypothesis

**Spherical geometry** should best capture antagonism because:
- Foes can be placed at **antipodal positions** (opposite sides of sphere)
- Maximum possible distance on a sphere
- Natural representation of "opposites"

## Running the Code

### Environment Setup

1. **Create a conda environment** (recommended):
```bash
conda create -n lsm_env python=3.9
conda activate lsm_env
```

2. **Install required packages**:
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn tqdm
```

Or install all at once:
```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn tqdm
```

**Required dependencies:**
- `numpy` - numerical computing
- `pandas` - data manipulation
- `matplotlib` - visualization
- `seaborn` - enhanced plotting
- `scipy` - optimization algorithms
- `scikit-learn` - train/test split and evaluation metrics
- `tqdm` - progress bars

### Running the Model

```bash
conda activate lsm_env
python3 lsm_implementation.py
```

**Configuration** (edit line 39 in `lsm_implementation.py`):
- Quick test: `N_NODES_TO_USE = 200` (~1 minute)
- Standard: `N_NODES_TO_USE = 500` (~5 minutes)
- Full: `N_NODES_TO_USE = 1000` (~15 minutes)

## Output

### 1. Training Progress
Each model shows:
- Progress bar with iterations
- Final loss value
- Learned parameters (α_pos, α_neg)
- Number of iterations and function evaluations

### 2. Results Table
Shows for each model:
- **AUC (Friends)**: How well the model predicts friend edges
- **AUC (Foes)**: How well the model predicts foe edges  
- **Test Acc**: Overall accuracy on held-out test set

### 3. Visualization
Saves `lsm_visualization.png` showing:
- 2D scatter plots of learned user positions
- Sample friend edges (green lines)
- Sample foe edges (red lines)
- Special constraints for Spherical (unit circle) and Hyperbolic (Poincaré disk)

### 4. Interpretation
- **AUC > 0.9**: Excellent prediction
- **AUC 0.8-0.9**: Good prediction  
- **AUC 0.7-0.8**: Fair prediction
- **AUC ~ 0.5**: Random guess (no predictive power)



## Key Findings to Look For

1. **Which geometry is best overall?**
2. **Do different geometries excel at different relationship types?**
   - Is Spherical best for foes (as hypothesized)?
   - Is Euclidean best for friends?
3. **How do alternative Euclidean distances compare?**
   - Does Manhattan or Chebyshev offer advantages?

## Files Generated

- `lsm_visualization.png`: Visual comparison of all 5 models
- `lsm_results.csv`: Numerical results table
- `lsm_full_output.log`: Complete training log (if using `tee`)

## For My Thesis

I will use these results to:
1. Compare model performance quantitatively (AUC scores)
2. Visualize how different geometries arrange users
3. Discuss why certain geometries work better
4. Explore the "shape" of social antagonism in this network

## for further customization

if modification is needed for this analysis:
- Adjust `N_NODES_TO_USE` for dataset size
- Change `max_iter` (line 383) for longer/shorter training
- Modify `DIM` (line 54) to use 3D or higher dimensional spaces
- Add more distance metrics or geometries by extending the model list

