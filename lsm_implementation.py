"""
Latent Space Model Implementation for Signed Networks
Comparing different geometries and distance metrics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("Loading dataset...")
# Load the Slashdot dataset
data = pd.read_csv('/Users/peidili/Desktop/capstone/soc-sign-Slashdot090221.txt', 
                   sep='\t', comment='#', header=None, 
                   names=['FromNodeId', 'ToNodeId', 'Sign'])

print(f"Dataset loaded: {len(data)} edges")
print(f"Positive edges (friends): {len(data[data['Sign'] == 1])}")
print(f"Negative edges (foes): {len(data[data['Sign'] == -1])}")

# For computational feasibility, we can either use all data or a subset
# Full dataset has 82,144 nodes and 549,202 edges
node_counts = pd.concat([data['FromNodeId'], data['ToNodeId']]).value_counts()

# Configuration: Set to None to use ALL nodes, or specify a number
# For quick testing: 1000 nodes (~40k edges, ~10 minutes)
# For good analysis: 2000 nodes (~100k edges, ~30 minutes)  
# For publication quality: 5000 nodes (~250k edges, ~2 hours)
# For FULL dataset: None (all 82k nodes, 549k edges, 6-12 hours)
N_NODES_TO_USE = 1000  # Fast testing with good coverage
USE_RANDOM_SAMPLE = True  # If True, randomly sample nodes; if False, use most active

if N_NODES_TO_USE is None:
    # Use ALL nodes
    print("\nFULL DATASET MODE: Using ALL nodes and edges!")
    active_nodes = data['FromNodeId'].unique().tolist()
    data_subset = data.copy()
else:
    if USE_RANDOM_SAMPLE:
        # Smart sampling: snowball from random seeds to get connected subgraph
        print(f"\nSNOWBALL SAMPLING: Building connected subgraph with ~{N_NODES_TO_USE} nodes")
        
        # Start with a random highly-connected seed node
        seed_candidates = node_counts[node_counts >= 20].index.tolist()
        seed_node = np.random.choice(seed_candidates)
        
        sampled_nodes = set([seed_node])
        candidates = set()
        
        # Snowball: iteratively add neighbors
        current_wave = [seed_node]
        while len(sampled_nodes) < N_NODES_TO_USE and current_wave:
            next_wave = []
            for node in current_wave:
                # Get neighbors of this node
                neighbors_out = data[data['FromNodeId'] == node]['ToNodeId'].values
                neighbors_in = data[data['ToNodeId'] == node]['FromNodeId'].values
                neighbors = set(neighbors_out) | set(neighbors_in)
                
                # Add new neighbors to candidates
                new_neighbors = neighbors - sampled_nodes
                candidates.update(new_neighbors)
            
            # Add some candidates to sampled nodes
            if candidates:
                batch_size = min(len(candidates), N_NODES_TO_USE - len(sampled_nodes))
                # Prioritize nodes with more connections
                candidate_list = list(candidates)
                candidate_degrees = [node_counts.get(n, 0) for n in candidate_list]
                
                # Weighted random sampling based on degree
                probs = np.array(candidate_degrees) / (np.sum(candidate_degrees) + 1e-10)
                selected = np.random.choice(candidate_list, size=min(batch_size, len(candidate_list)), 
                                          replace=False, p=probs)
                
                sampled_nodes.update(selected)
                next_wave = list(selected)
                candidates -= set(selected)
            else:
                # If no more candidates, start from a new seed
                remaining_seeds = [n for n in seed_candidates if n not in sampled_nodes]
                if remaining_seeds and len(sampled_nodes) < N_NODES_TO_USE:
                    new_seed = np.random.choice(remaining_seeds)
                    sampled_nodes.add(new_seed)
                    next_wave = [new_seed]
                else:
                    break
            
            current_wave = next_wave
        
        active_nodes = list(sampled_nodes)
        print(f"   Sampled {len(active_nodes)} nodes using snowball method")
    else:
        # Use subset of most active nodes
        print(f"\nTOP NODES: Selecting {N_NODES_TO_USE} most active nodes")
        active_nodes = node_counts[node_counts >= 10].index.tolist()[:N_NODES_TO_USE]
    
    data_subset = data[(data['FromNodeId'].isin(active_nodes)) & 
                       (data['ToNodeId'].isin(active_nodes))].copy()

print(f"\nWorking with {len(active_nodes)} nodes and {len(data_subset)} edges")
print(f"This represents {len(data_subset)/len(data)*100:.1f}% of all edges in the network")
print(f"Average degree: {len(data_subset)*2/len(active_nodes):.1f}")

# Estimate runtime
if len(active_nodes) < 1000:
    est_time = "~5-10 minutes"
elif len(active_nodes) < 5000:
    est_time = "~30-60 minutes"
elif len(active_nodes) < 20000:
    est_time = "~2-4 hours"
else:
    est_time = "~4-8 hours (or more)"

print(f"\nEstimated total runtime: {est_time}")
print(f"   (Training 5 models with {len(active_nodes)} nodes × 2D = {len(active_nodes)*2 + 2} parameters each)")
print(f"   (Processing {len(data_subset)} edges per iteration)")

if len(active_nodes) > 10000:
    print("\nWARNING: Very large dataset!")
    print("   Consider starting with N_NODES_TO_USE = 2000 for testing")
    print("   To proceed anyway, the script will continue in 5 seconds...")
    import time
    time.sleep(5)

# Create node ID mapping
node_mapping = {old_id: new_id for new_id, old_id in enumerate(active_nodes)}
data_subset['From'] = data_subset['FromNodeId'].map(node_mapping)
data_subset['To'] = data_subset['ToNodeId'].map(node_mapping)

# Train/test split
train_data, test_data = train_test_split(data_subset, test_size=0.15, random_state=42)

print(f"Training set: {len(train_data)} edges")
print(f"Test set: {len(test_data)} edges")

N_NODES = len(active_nodes)
DIM = 2  # 2D latent space for visualization

print(f"Latent space dimension: {DIM}D")
print(f"Total parameters to optimize per model: {N_NODES * DIM + 2}")


# ========================================
# DISTANCE FUNCTIONS
# ========================================

def euclidean_distance(pos_i, pos_j):
    """L2 norm - standard Euclidean distance"""
    return np.linalg.norm(pos_i - pos_j)

def manhattan_distance(pos_i, pos_j):
    """L1 norm - Manhattan/city block distance"""
    return np.sum(np.abs(pos_i - pos_j))

def chebyshev_distance(pos_i, pos_j):
    """L∞ norm - Chebyshev/chessboard distance"""
    return np.max(np.abs(pos_i - pos_j))

def spherical_distance(pos_i, pos_j):
    """Great circle distance on a sphere (single pair)"""
    # Normalize positions to unit sphere
    pos_i_norm = pos_i / (np.linalg.norm(pos_i) + 1e-10)
    pos_j_norm = pos_j / (np.linalg.norm(pos_j) + 1e-10)
    
    # Great circle distance
    dot_product = np.clip(np.dot(pos_i_norm, pos_j_norm), -1.0, 1.0)
    return np.arccos(dot_product)

def spherical_distance_vectorized(pos_i, pos_j):
    """Vectorized great circle distance on a sphere"""
    # Normalize positions to unit sphere
    norms_i = np.linalg.norm(pos_i, axis=1, keepdims=True) + 1e-10
    norms_j = np.linalg.norm(pos_j, axis=1, keepdims=True) + 1e-10
    pos_i_norm = pos_i / norms_i
    pos_j_norm = pos_j / norms_j
    
    # Great circle distance (vectorized dot product)
    dot_products = np.sum(pos_i_norm * pos_j_norm, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    return np.arccos(dot_products)

def hyperbolic_distance(pos_i, pos_j):
    """Hyperbolic distance in the Poincaré disk model (single pair)"""
    # Ensure positions are inside the unit disk
    norm_i = np.linalg.norm(pos_i)
    norm_j = np.linalg.norm(pos_j)
    
    # Project to disk if outside (with safety margin)
    if norm_i >= 0.99:
        pos_i = pos_i / norm_i * 0.99
    if norm_j >= 0.99:
        pos_j = pos_j / norm_j * 0.99
    
    # Hyperbolic distance formula
    diff_squared = np.sum((pos_i - pos_j) ** 2)
    norm_i_sq = np.sum(pos_i ** 2)
    norm_j_sq = np.sum(pos_j ** 2)
    
    numerator = 2 * diff_squared
    denominator = (1 - norm_i_sq) * (1 - norm_j_sq) + 1e-10
    
    return np.arccosh(1 + numerator / denominator)

def hyperbolic_distance_vectorized(pos_i, pos_j):
    """Vectorized hyperbolic distance in the Poincaré disk model"""
    # Ensure positions are inside the unit disk
    norms_i = np.linalg.norm(pos_i, axis=1)
    norms_j = np.linalg.norm(pos_j, axis=1)
    
    # Project to disk if outside (with safety margin)
    mask_i = norms_i >= 0.99
    mask_j = norms_j >= 0.99
    if np.any(mask_i):
        pos_i[mask_i] = pos_i[mask_i] / norms_i[mask_i, np.newaxis] * 0.99
    if np.any(mask_j):
        pos_j[mask_j] = pos_j[mask_j] / norms_j[mask_j, np.newaxis] * 0.99
    
    # Hyperbolic distance formula (vectorized)
    diff_squared = np.sum((pos_i - pos_j) ** 2, axis=1)
    norm_i_sq = np.sum(pos_i ** 2, axis=1)
    norm_j_sq = np.sum(pos_j ** 2, axis=1)
    
    numerator = 2 * diff_squared
    denominator = (1 - norm_i_sq) * (1 - norm_j_sq) + 1e-10
    
    return np.arccosh(np.clip(1 + numerator / denominator, 1.0, None))


# ========================================
# SIGNED LATENT SPACE MODEL
# ========================================

class SignedLSM:
    def __init__(self, n_nodes, dim=2, distance_func=euclidean_distance, name="LSM"):
        self.n_nodes = n_nodes
        self.dim = dim
        self.distance_func = distance_func
        self.name = name
        self.positions = None
        self.alpha_pos = 0.0  # intercept for positive links
        self.alpha_neg = 0.0  # intercept for negative links
        self.edge_arrays = None  # Cache edge data as numpy arrays
        self.iter_count = 0
        self.pbar = None
        
    def initialize_positions(self):
        """Initialize random positions in latent space"""
        if 'hyperbolic' in self.name.lower():
            # Initialize in Poincaré disk
            self.positions = np.random.randn(self.n_nodes, self.dim) * 0.3
        elif 'spherical' in self.name.lower():
            # Initialize on sphere
            self.positions = np.random.randn(self.n_nodes, self.dim)
            self.positions = self.positions / np.linalg.norm(self.positions, axis=1, keepdims=True)
        else:
            # Initialize in Euclidean space
            self.positions = np.random.randn(self.n_nodes, self.dim) * 0.5
        
        self.alpha_pos = 0.0
        self.alpha_neg = 0.0
    
    def compute_log_likelihood(self, params, edge_i, edge_j, edge_signs):
        """
        Compute log-likelihood of observed edges
        
        Model:
        log(P(link=+1) / P(link=0)) = alpha_pos - distance(i,j)
        log(P(link=-1) / P(link=0)) = alpha_neg + distance(i,j)
        """
        # Unpack parameters
        positions = params[:-2].reshape(self.n_nodes, self.dim)
        alpha_pos = params[-2]
        alpha_neg = params[-1]
        
        # Get positions for all edges at once
        pos_i = positions[edge_i]
        pos_j = positions[edge_j]
        
        # Compute distances based on geometry type
        if self.distance_func == euclidean_distance:
            # Vectorized Euclidean distance
            distances = np.linalg.norm(pos_i - pos_j, axis=1)
        elif self.distance_func == manhattan_distance:
            # Vectorized Manhattan distance
            distances = np.sum(np.abs(pos_i - pos_j), axis=1)
        elif self.distance_func == chebyshev_distance:
            # Vectorized Chebyshev distance
            distances = np.max(np.abs(pos_i - pos_j), axis=1)
        elif self.distance_func == spherical_distance:
            # Vectorized spherical distance
            distances = spherical_distance_vectorized(pos_i, pos_j)
        elif self.distance_func == hyperbolic_distance:
            # Vectorized hyperbolic distance
            distances = hyperbolic_distance_vectorized(pos_i.copy(), pos_j.copy())
        else:
            # Fallback (should not reach here)
            distances = np.array([
                self.distance_func(pos_i[k], pos_j[k])
                for k in range(len(edge_i))
            ])
        
        # Log odds
        logit_pos = alpha_pos - distances
        logit_neg = alpha_neg + distances
        
        # Convert to probabilities
        exp_pos = np.exp(np.clip(logit_pos, -20, 20))
        exp_neg = np.exp(np.clip(logit_neg, -20, 20))
        denominator = 1 + exp_pos + exp_neg
        
        # Select probabilities based on sign
        prob_pos = exp_pos / denominator
        prob_neg = exp_neg / denominator
        
        probs = np.where(edge_signs == 1, prob_pos, prob_neg)
        log_likelihood = np.sum(np.log(probs + 1e-10))
        
        return -log_likelihood  # Return negative for minimization
    
    def _callback(self, params):
        """Callback for optimizer - called after each iteration"""
        if self.pbar is not None:
            self.pbar.update(1)
    
    def fit(self, train_edges, max_iter=100):
        """Fit the model using optimization"""
        print(f"\nTraining {self.name}...")
        
        self.initialize_positions()
        
        # Convert edge data to numpy arrays for faster access
        edge_i = train_edges['From'].values
        edge_j = train_edges['To'].values
        edge_signs = train_edges['Sign'].values
        
        # Pack parameters: [positions (flattened), alpha_pos, alpha_neg]
        initial_params = np.concatenate([
            self.positions.flatten(),
            [self.alpha_pos, self.alpha_neg]
        ])
        
        # Initialize progress bar
        self.iter_count = 0
        self.pbar = tqdm(total=max_iter, desc=f"  Optimizing", unit="iter")
        
        # Optimize with more lenient convergence criteria
        result = minimize(
            self.compute_log_likelihood,
            initial_params,
            args=(edge_i, edge_j, edge_signs),
            method='L-BFGS-B',
            options={
                'maxiter': max_iter,
                'disp': False,
                'ftol': 1e-6,  # More lenient function tolerance
                'gtol': 1e-5,  # More lenient gradient tolerance
            },
            callback=self._callback
        )
        
        # Close progress bar
        self.pbar.close()
        self.pbar = None
        
        # Unpack parameters
        self.positions = result.x[:-2].reshape(self.n_nodes, self.dim)
        self.alpha_pos = result.x[-2]
        self.alpha_neg = result.x[-1]
        
        print(f"  Optimization completed. Final loss: {result.fun:.2f}")
        print(f"  Alpha_pos: {self.alpha_pos:.3f}, Alpha_neg: {self.alpha_neg:.3f}")
        print(f"  Iterations: {result.nit}, Function evals: {result.nfev}")
        
        return result
    
    def predict_proba(self, edges_df):
        """Predict probabilities for edges"""
        edge_i = edges_df['From'].values
        edge_j = edges_df['To'].values
        edge_signs = edges_df['Sign'].values
        
        # Get positions
        pos_i = self.positions[edge_i]
        pos_j = self.positions[edge_j]
        
        # Compute distances (vectorized)
        if self.distance_func == euclidean_distance:
            distances = np.linalg.norm(pos_i - pos_j, axis=1)
        elif self.distance_func == manhattan_distance:
            distances = np.sum(np.abs(pos_i - pos_j), axis=1)
        elif self.distance_func == chebyshev_distance:
            distances = np.max(np.abs(pos_i - pos_j), axis=1)
        elif self.distance_func == spherical_distance:
            distances = spherical_distance_vectorized(pos_i, pos_j)
        elif self.distance_func == hyperbolic_distance:
            distances = hyperbolic_distance_vectorized(pos_i.copy(), pos_j.copy())
        else:
            distances = np.array([
                self.distance_func(pos_i[k], pos_j[k])
                for k in range(len(edge_i))
            ])
        
        logit_pos = self.alpha_pos - distances
        logit_neg = self.alpha_neg + distances
        
        exp_pos = np.exp(np.clip(logit_pos, -20, 20))
        exp_neg = np.exp(np.clip(logit_neg, -20, 20))
        denominator = 1 + exp_pos + exp_neg
        
        # Unconditional probabilities
        prob_pos_uncond = exp_pos / denominator
        prob_neg_uncond = exp_neg / denominator
        
        # CONDITIONAL probabilities (given that a link exists)
        prob_link = prob_pos_uncond + prob_neg_uncond
        prob_pos_cond = prob_pos_uncond / (prob_link + 1e-10)
        prob_neg_cond = prob_neg_uncond / (prob_link + 1e-10)
        
        return pd.DataFrame({
            'prob_pos': prob_pos_cond,  # P(friend | link exists)
            'prob_neg': prob_neg_cond,  # P(foe | link exists)
            'prob_pos_uncond': prob_pos_uncond,  # P(friend link)
            'prob_neg_uncond': prob_neg_uncond,  # P(foe link)
            'distance': distances,
            'true_sign': edge_signs
        })
    
    def evaluate(self, test_edges):
        """
        Evaluate model on test set using AUC
        
        We use UNCONDITIONAL probabilities to differentiate how well
        the model predicts friends vs foes.
        """
        preds = self.predict_proba(test_edges)
        
        # Convert signs to binary: 1 for friends, 0 for foes
        y_true = (preds['true_sign'] == 1).astype(int)
        
        # AUC using UNCONDITIONAL probabilities
        # This measures the raw probability the model assigns to each link type
        auc_friends = roc_auc_score(y_true, preds['prob_pos_uncond'])
        auc_foes = roc_auc_score(1 - y_true, preds['prob_neg_uncond'])
        
        # Sign prediction accuracy using conditional probabilities
        predicted_sign = (preds['prob_pos'] > preds['prob_neg']).astype(int)
        accuracy = np.mean(predicted_sign == y_true)
        
        return auc_friends, auc_foes, accuracy


# ========================================
# TRAIN ALL MODELS
# ========================================

models = [
    SignedLSM(N_NODES, DIM, euclidean_distance, "Euclidean (L2)"),
    SignedLSM(N_NODES, DIM, manhattan_distance, "Manhattan (L1)"),
    SignedLSM(N_NODES, DIM, chebyshev_distance, "Chebyshev (L∞)"),
    SignedLSM(N_NODES, DIM, spherical_distance, "Spherical"),
    SignedLSM(N_NODES, DIM, hyperbolic_distance, "Hyperbolic (Poincaré)")
]

results = []

print("\n" + "="*60)
print("TRAINING ALL MODELS")
print("="*60)

import time

for idx, model in enumerate(models, 1):
    print(f"\n[{idx}/{len(models)}] {model.name}")
    print("-" * 60)
    
    # Train (adjust iterations based on dataset size)
    start_time = time.time()
    if N_NODES < 1000:
        max_iter = 50
    elif N_NODES < 5000:
        max_iter = 30  # Larger datasets converge slower
    else:
        max_iter = 20  # Very large datasets
    
    model.fit(train_data, max_iter=max_iter)
    train_time = time.time() - start_time
    
    # Evaluate
    print("  Evaluating on test set...")
    auc_pos, auc_neg, test_acc = model.evaluate(test_data)
    
    results.append({
        'Model': model.name,
        'AUC (Friends)': auc_pos,
        'AUC (Foes)': auc_neg,
        'Test Acc': test_acc,
        'Train Time (s)': train_time
    })
    print(f"  AUC Friends: {auc_pos:.4f}, AUC Foes: {auc_neg:.4f}, Test Acc: {test_acc:.4f}")
    print(f"  Training time: {train_time:.1f}s ({train_time/60:.1f} min)")
    
    # Save intermediate results
    pd.DataFrame(results).to_csv('/Users/peidili/Desktop/capstone/lsm_results_intermediate.csv', index=False)
    print(f"  Intermediate results saved to /Users/peidili/Desktop/capstone/lsm_results_intermediate.csv")

# Print results table
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

print("\n" + "="*60)
print("INTERPRETATION")
print("="*60)
best_friends = results_df.loc[results_df['AUC (Friends)'].idxmax()]
best_foes = results_df.loc[results_df['AUC (Foes)'].idxmax()]
print(f"Best model for predicting FRIENDS: {best_friends['Model']} (AUC: {best_friends['AUC (Friends)']:.4f})")
print(f"Best model for predicting FOES: {best_foes['Model']} (AUC: {best_foes['AUC (Foes)']:.4f})")

print("\nKey Findings:")
print("- AUC > 0.9: Excellent prediction")
print("- AUC 0.8-0.9: Good prediction")
print("- AUC 0.7-0.8: Fair prediction")
print("- AUC ~ 0.5: Random guess (no better than chance)")

if best_foes['Model'] == 'Spherical':
    print("\nHYPOTHESIS CONFIRMED: Spherical geometry best captures antagonism!")
    print("  (Foes are placed at antipodal positions on the sphere)")
else:
    print(f"\nDifferent result: {best_foes['Model']} works best for foes in this network")


# ========================================
# VISUALIZATION
# ========================================

print("\nGenerating visualizations...")

# Create figure with mixed 2D and 3D subplots
fig = plt.figure(figsize=(20, 12))

# Create subplots: 4 regular 2D plots + 1 3D plot for hyperbolic
ax1 = plt.subplot(2, 3, 1)
ax2 = plt.subplot(2, 3, 2)
ax3 = plt.subplot(2, 3, 3)
ax4 = plt.subplot(2, 3, 4)
ax5 = plt.subplot(2, 3, 5, projection='3d')  # 3D for Hyperbolic
axes = [ax1, ax2, ax3, ax4, ax5]

# For large datasets, subsample for visualization
MAX_NODES_VIZ = 1000
MAX_EDGES_VIZ = 500

for idx, model in enumerate(models):
    ax = axes[idx]
    
    positions = model.positions
    
    # Subsample nodes if needed
    if N_NODES > MAX_NODES_VIZ:
        node_sample = np.random.choice(N_NODES, MAX_NODES_VIZ, replace=False)
        viz_positions = positions[node_sample]
        print(f"  Visualizing {MAX_NODES_VIZ}/{N_NODES} nodes for {model.name}")
    else:
        viz_positions = positions
        node_sample = np.arange(N_NODES)
    
    # Special 3D visualization for Hyperbolic model
    if 'hyperbolic' in model.name.lower() or 'poincaré' in model.name.lower():
        # Map Poincaré disk to hyperboloid model for 3D visualization
        # Using the upper sheet of the hyperboloid: x^2 + y^2 - z^2 = -1, z > 0
        x = viz_positions[:, 0]
        y = viz_positions[:, 1]
        r_squared = x**2 + y**2
        
        # Ensure points are inside the disk
        r_squared = np.clip(r_squared, 0, 0.99)
        
        # Map to hyperboloid: z = sqrt(1 + x^2 + y^2)
        z = np.sqrt(1 + r_squared)
        
        # Plot 3D scatter
        ax.scatter(x, y, z, alpha=0.6, s=30, c='lightblue', edgecolors='black', linewidth=0.5)
        
        # Draw the hyperboloid surface
        theta = np.linspace(0, 2*np.pi, 30)
        r = np.linspace(0, 0.99, 20)
        R, THETA = np.meshgrid(r, theta)
        X = R * np.cos(THETA)
        Y = R * np.sin(THETA)
        Z = np.sqrt(1 + R**2)
        ax.plot_surface(X, Y, Z, alpha=0.1, color='gray', edgecolor='none')
        
        # Set labels
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z (curvature)')
        ax.view_init(elev=20, azim=45)
    else:
        # Standard 2D plot
        ax.scatter(viz_positions[:, 0], viz_positions[:, 1], 
                   alpha=0.6, s=30, c='lightblue', edgecolors='black', linewidth=0.5)
    
    # Sample edges to visualize (prioritize edges between sampled nodes)
    if N_NODES > MAX_NODES_VIZ:
        node_set = set(node_sample)
        sample_mask = train_data['From'].isin(node_set) & train_data['To'].isin(node_set)
        eligible_edges = train_data[sample_mask]
        sample_edges = eligible_edges.sample(min(MAX_EDGES_VIZ, len(eligible_edges)))
    else:
        sample_edges = train_data.sample(min(MAX_EDGES_VIZ, len(train_data)))
    
    # Create mapping for visualization
    if N_NODES > MAX_NODES_VIZ:
        viz_map = {old_idx: new_idx for new_idx, old_idx in enumerate(node_sample)}
    
    for _, edge in sample_edges.iterrows():
        i, j, sign = int(edge['From']), int(edge['To']), edge['Sign']
        
        if N_NODES > MAX_NODES_VIZ:
            if i not in viz_map or j not in viz_map:
                continue
            i, j = viz_map[i], viz_map[j]
        
        x_coords = [viz_positions[i, 0], viz_positions[j, 0]]
        y_coords = [viz_positions[i, 1], viz_positions[j, 1]]
        
        # Plot edges differently for 3D vs 2D
        if 'hyperbolic' in model.name.lower() or 'poincaré' in model.name.lower():
            # 3D edges on hyperboloid
            r_i = np.sqrt(viz_positions[i, 0]**2 + viz_positions[i, 1]**2)
            r_j = np.sqrt(viz_positions[j, 0]**2 + viz_positions[j, 1]**2)
            z_coords = [np.sqrt(1 + min(r_i**2, 0.99)), np.sqrt(1 + min(r_j**2, 0.99))]
            
            color = 'g' if sign == 1 else 'r'
            ax.plot(x_coords, y_coords, z_coords, color=color, alpha=0.15, linewidth=0.5)
        else:
            # 2D edges
            if sign == 1:
                ax.plot(x_coords, y_coords, 'g-', alpha=0.15, linewidth=0.5)
            else:
                ax.plot(x_coords, y_coords, 'r-', alpha=0.15, linewidth=0.5)
    
    ax.set_title(f'{model.name}\nAUC Friends: {results[idx]["AUC (Friends)"]:.3f}, Foes: {results[idx]["AUC (Foes)"]:.3f}',
                 fontsize=11, fontweight='bold')
    
    if not ('hyperbolic' in model.name.lower() or 'poincaré' in model.name.lower()):
        ax.set_xlabel('Dimension 1')
        ax.set_ylabel('Dimension 2')
        ax.grid(True, alpha=0.3)
    
    # Add special formatting for spherical
    if 'spherical' in model.name.lower():
        circle = plt.Circle((0, 0), 1.0, fill=False, color='black', linestyle='--', linewidth=2)
        ax.add_patch(circle)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect('equal')
    
    # Hyperbolic is now 3D, so no need for circle constraint in 2D

# Note: We now have 5 subplots (no need to remove 6th)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='green', alpha=0.5, label='Friend link (+1)'),
    Patch(facecolor='red', alpha=0.5, label='Foe link (-1)'),
    Patch(facecolor='lightblue', edgecolor='black', label='Node')
]
fig.legend(handles=legend_elements, loc='lower right', fontsize=10)

title = f'Latent Space Models for Signed Networks: Geometry Comparison\n({N_NODES} nodes, {len(train_data)} training edges)'
plt.suptitle(title, fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('/Users/peidili/Desktop/capstone/assets/lsm_visualization.png', dpi=300, bbox_inches='tight')
print(f"Visualization saved to /Users/peidili/Desktop/capstone/assets/lsm_visualization.png")

if N_NODES > MAX_NODES_VIZ:
    print(f"  (Showing {MAX_NODES_VIZ} sampled nodes and {MAX_EDGES_VIZ} edges per model for clarity)")

# Save results
results_df.to_csv('/Users/peidili/Desktop/capstone/lsm_results.csv', index=False)
print("Results saved to /Users/peidili/Desktop/capstone/lsm_results.csv")

plt.show()

print("\n" + "="*60)
print("Analysis complete!")
print("="*60)

