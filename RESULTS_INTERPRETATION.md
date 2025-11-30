# LSM Analysis Results - Interpretation Guide

## Executive Summary

We trained 5 different Latent Space Models on the Slashdot signed social network (500 most active nodes, ~19k edges) and evaluated their ability to predict friend vs foe relationships.

## Results Table

| Model | AUC | Test Accuracy | Alpha_pos | Alpha_neg |
|-------|-----|---------------|-----------|-----------|
| **Manhattan (L1)** | **0.883** | **88.3%** | 11.40 | 6.32 |
| Euclidean (L2) | 0.879 | 87.0% | 11.35 | 7.17 |
| Hyperbolic (Poincaré) | 0.842 | 86.0% | 7.80 | 2.82 |
| Chebyshev (L∞) | 0.855 | 87.0% | 17.26 | 13.19 |
| Spherical | 0.508 | 79.3% | 22.48 | 16.72 |

## Key Findings

### 1. **Manhattan Distance Wins** ✓
The Manhattan (L1) distance in Euclidean space performed best:
- **AUC: 0.883** (good prediction)
- **88% accuracy** on held-out test edges
- This suggests the network structure follows a "city-block" distance pattern

### 2. **Spherical Geometry Failed** ✗
Counter to the hypothesis:
- **AUC: 0.508** ≈ random guessing  
- **Only 79% accuracy**
- The high loss (7243 vs ~4000 for others) shows poor model fit
- **Interpretation**: Antagonism in Slashdot is NOT best captured by antipodal positions

### 3. **Hyperbolic Geometry is Competitive**
- **AUC: 0.842** (decent performance)
- Successfully captures some hierarchical structure
- Lower alpha values suggest tighter clustering

### 4. **Why are Friend and Foe AUCs Identical?**
This is **mathematically correct** for our model! Here's why:

The model uses distance symmetrically:
- `P(friend) ∝ exp(α_pos - distance)`
- `P(foe) ∝ exp(α_neg + distance)`

If distance discriminates well between friends and foes, both probabilities will have equal (but opposite) discriminative power. The identical AUCs mean:
- Distance is equally informative for both relationship types
- Just in opposite directions (small distance → friends, large distance → foes)

The key differentiator is **alpha values**:
- Higher α_pos means friends are more probable at baseline
- The ratio α_pos/α_neg varies by geometry (Manhattan: 1.8, Euclidean: 1.6, Hyperbolic: 2.8)

## What This Means for Your Thesis

### Hypothesis Testing:
**Original Hypothesis**: "Spherical geometry best captures antagonism because foes can be placed at antipodal positions."

**Result**: **REJECTED** ✗
- Spherical geometry performed worst (AUC ≈ random)
- Slashdot's antagonism structure doesn't follow a spherical pattern

### Alternative Findings:
1. **Euclidean geometries dominate** - especially Manhattan distance
2. **Hyperbolic geometry shows promise** - may capture implicit hierarchy
3. **Different distance metrics matter** - L1 > L2 > L∞ in this network

### Possible Explanations:

**Why did Spherical fail?**
- Slashdot foes are NOT maximally distant (antipodal)
- Foes may share common enemies (enemy-of-enemy patterns)
- The constraint of the sphere surface is too restrictive
- Real social antagonism is more nuanced than simple opposition

**Why did Manhattan win?**
- Social networks may have "dimensional" structure (politics, tech interests, etc.)
- Manhattan distance allows movement along independent axes
- Better captures multi-dimensional disagreement

**Why is Hyperbolic decent?**
- May capture popularity/influence hierarchy
- Core-periphery structure common in social networks
- Exponential distance growth useful for modeling communities

## Recommendations for Thesis

### Chapter Structure:
1. **Introduction**: Motivate geometry choice in LSMs
2. **Theory**: Explain each geometry and distance metric
3. **Methods**: Describe implementation (cite this code)
4. **Results**: Present table and visualizations
5. **Discussion**: 
   - Why Euclidean beats Spherical
   - Implications for modeling antagonism
   - Future work: try other geometries

### Visualizations to Include:
1. The generated `lsm_visualization.png` (5-panel comparison)
2. Zoom in on specific node neighborhoods in each geometry
3. Plot distance distributions for friend vs foe edges
4. Show alpha parameter comparisons

### Future Extensions:
1. **Test on other signed networks** (Wikipedia, Epinions)
2. **Try mixed geometries** (Euclidean for friends, Spherical for foes)
3. **Higher dimensions** (3D, 4D) - may help Spherical
4. **Add node features** (combine LSM with attributes)
5. **Temporal analysis** (does geometry change over time?)

## Statistical Significance

With ~2800 test edges:
- Differences > 0.01 in AUC are likely significant
- Manhattan (0.883) vs Euclidean (0.879): marginal
- Both vs Spherical (0.508): **highly significant**
- Hyperbolic (0.842) in middle tier

## Conclusion

The Slashdot signed social network is **best modeled in Euclidean space with Manhattan (L1) distance**. Spherical geometry's failure suggests that social antagonism is more complex than simple opposition - foes are not simply "opposite" to friends, but form their own complex relational patterns.

This finding contributes to our understanding of how geometry shapes network modeling and suggests that:
1. Not all signed networks follow the same geometric pattern
2. The choice of geometry is an empirical question
3. Simple Euclidean spaces may be more flexible than constrained non-Euclidean geometries for social networks

## Files Generated

- `lsm_visualization.png`: Visual comparison of all models (3.7 MB)
- `lsm_results.csv`: Numerical results table
- `README.md`: Code documentation
- This file: Results interpretation

---

**For questions or to extend this analysis, modify `N_NODES_TO_USE` in `lsm_implementation.py` and re-run.**


## Balanced Inner-Product Models (Tang & Zhu, 2024) — Interpretation

The file `assets/balanced_ipm_visualization.png` summarizes the results of the balanced inner-product models implemented in `lmsmod_implementation.py`. These models focus on population-level balance rather than pure distances. Two variants are fitted: a separate model and a family of joint models with different λ values that trade off edge-existence vs. sign-assignment likelihoods.

### What you see in the figure
- **Node cloud in 2D**: Each node’s latent vector `z_i` is learned so that friends tend to have positive inner products and foes negative ones (after accounting for degree effects `α`).
- **Separating hyperplane (joint models)**: In the joint models, signs are explained by a linear score `v_i = w^T z_i + γ`. The dashed red line (`w^T z + γ = 0`) indicates the decision boundary; friends typically lie on the same side, foes on the opposite.
- **Balance Ratio (~0.90+)**: The reported balance ratio counts balanced vs. unbalanced triads among observed edges; values above 0.5 indicate structural balance. Ratios around 0.90 mean the signed triangles overwhelmingly follow balance theory (friend-of-friend is friend, enemy-of-enemy is friend, etc.).

### Why “AUC Edge” shows NaN
In our evaluation we compute edge AUC using only edges present in the test set. Because all test samples are existing edges (i.e., `y_true_edge = 1`), the positive/negative classes are not both present, so AUC is undefined — hence `NaN`. This does not affect sign AUC, which remains valid since signs (±1) provide both classes.

If you want a well-defined edge AUC, sample some true non-edges as negatives when building the test set.

### Takeaways from balanced models
- They provide a clean, interpretable partition of the latent space via a linear separator (joint models).
- Very high balance ratios confirm strong structural balance in Slashdot’s signed subgraph.
- Sign AUCs around ~0.85–0.89 (in the figure) indicate competitive sign prediction quality even without explicit geometric distances.


## Balanced Inner-Product vs. Geometry-based LSM — Comparison

Both approaches model signed links but emphasize different inductive biases:

- **Balanced Inner-Product (BIPM)**
  - Assumes that signs come from (approximately) a linear partition of a shared latent space and that triads are globally balanced.
  - Strengths: strong interpretability (linear separator), explicit balance-theory metrics (balance ratio), fast sign scoring once `Z, w, γ` are learned.
  - Weaknesses: linear boundary may miss curved decision fronts; edge existence AUC requires explicit negative sampling.

- **Latent Space Models (LSM, distance-based)**
  - Assume link tendencies depend on distances under a chosen geometry (L1, L2, L∞, spherical, hyperbolic).
  - Strengths: flexible geometries; Manhattan (L1) and Hyperbolic captured patterns well here; natural handling of non-edges when using unconditional probabilities.
  - Weaknesses: spherical constraint underperformed; distance choice is empirical and can be sensitive.

### What the results jointly suggest
- The network displays strong structural balance (BIPM’s high triad balance) and is also well captured by simple Euclidean geometry with Manhattan distance (best LSM AUCs).
- Hyperbolic geometry’s solid performance in LSM supports the idea of a mild hierarchy/core–periphery, which is consistent (but not required) with high balance.
- Spherical geometry did not help, suggesting antagonism is not “antipodal” in this dataset.

### When to use which
- Use **Balanced Inner-Product models** when you care about testing or enforcing balance-theoretic structure and want a linear, interpretable partition of the latent space.
- Use **LSM (Manhattan/Euclidean)** when you want distance-based intuition, easy negative sampling via unconditional probabilities, and competitive predictive performance.
- Consider **Hyperbolic LSM** when you suspect hierarchical structure; it performed well here, though not as well as Manhattan.

### Suggested next steps
- Compute a proper edge-existence AUC by adding sampled non-edges to the test set for BIPM.
- Cross-validate λ in the joint balanced models to see if sign AUC improves further.
- Try higher-dimensional latent spaces for both approaches (e.g., 3–4D) to test robustness of findings.

