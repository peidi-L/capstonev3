"""
Balanced Inner-Product Models for Signed Networks
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
import os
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

# For computational feasibility, use a subset
node_counts = pd.concat([data['FromNodeId'], data['ToNodeId']]).value_counts()
N_NODES_TO_USE = 300
USE_RANDOM_SAMPLE = True

if N_NODES_TO_USE is None:
    active_nodes = data['FromNodeId'].unique().tolist()
    data_subset = data.copy()
else:
    if USE_RANDOM_SAMPLE:
        print(f"\nSNOWBALL SAMPLING: Building connected subgraph with ~{N_NODES_TO_USE} nodes")
        seed_candidates = node_counts[node_counts >= 20].index.tolist()
        if len(seed_candidates) == 0:
            # Fallback: use top-degree nodes if threshold yields none
            seed_candidates = node_counts.index.tolist()[:max(1, min(1000, len(node_counts)))]
        seed_node = np.random.choice(seed_candidates)
        
        sampled_nodes = set([seed_node])
        candidates = set()
        current_wave = [seed_node]
        
        while len(sampled_nodes) < N_NODES_TO_USE and current_wave:
            next_wave = []
            for node in current_wave:
                neighbors_out = data[data['FromNodeId'] == node]['ToNodeId'].values
                neighbors_in = data[data['ToNodeId'] == node]['FromNodeId'].values
                neighbors = set(neighbors_out) | set(neighbors_in)
                new_neighbors = neighbors - sampled_nodes
                candidates.update(new_neighbors)
            
            if candidates:
                batch_size = min(len(candidates), N_NODES_TO_USE - len(sampled_nodes))
                candidate_list = list(candidates)
                candidate_degrees = np.array([node_counts.get(n, 0) for n in candidate_list], dtype=float)
                denom = np.sum(candidate_degrees)
                if denom <= 0 or not np.isfinite(denom):
                    # Uniform if degrees degenerate
                    probs = np.ones_like(candidate_degrees) / len(candidate_degrees)
                else:
                    probs = candidate_degrees / denom
                selected = np.random.choice(candidate_list, size=min(batch_size, len(candidate_list)), 
                                          replace=False, p=probs)
                sampled_nodes.update(selected)
                next_wave = list(selected)
                candidates -= set(selected)
            else:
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
        print(f"\nTOP NODES: Selecting {N_NODES_TO_USE} most active nodes")
        active_nodes = node_counts[node_counts >= 10].index.tolist()[:N_NODES_TO_USE]
    
    data_subset = data[(data['FromNodeId'].isin(active_nodes)) & 
                       (data['ToNodeId'].isin(active_nodes))].copy()

print(f"\nWorking with {len(active_nodes)} nodes and {len(data_subset)} edges")
print(f"This represents {len(data_subset)/len(data)*100:.1f}% of all edges in the network")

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

# ========================================
# BALANCED INNER-PRODUCT MODELS
# ========================================

def sigmoid(x):
    """Sigmoid function"""
    return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

def log_sigmoid(x):
    """Log sigmoid function for numerical stability"""
    x = np.clip(x, -20, 20)
    return -np.log(1 + np.exp(-x))

def log1m_sigmoid(x):
    """Log(1 - sigmoid(x)) for numerical stability"""
    x = np.clip(x, -20, 20)
    return -x - np.log(1 + np.exp(-x))

class BalancedInnerProductModel:
    """
    Implements balanced inner-product models for signed networks
    Models population-level balance in signed networks
    """
    
    def __init__(self, n_nodes, dim=2, model_type='joint', lambda_weight=0.5, name="Balanced IPM"):
        self.n_nodes = n_nodes
        self.dim = dim
        self.model_type = model_type  # 'separate' or 'joint'
        self.lambda_weight = lambda_weight  # For joint estimation
        self.name = name
        
        # Initialize parameters
        self.alpha = None  # Degree heterogeneity parameters
        self.Z = None      # Latent positions
        self.v = None      # Latent polar variables (for separate model)
        self.w = None      # Linear weights (for joint model)
        self.gamma = None  # Intercept (for joint model)
        
        # For identifiability constraints
        self.Jn = None  # Centering matrix
        
    def initialize_parameters(self):
        """Initialize parameters with identifiability constraints"""
        # Degree heterogeneity parameters
        self.alpha = np.random.randn(self.n_nodes) * 0.1
        
        # Latent positions
        self.Z = np.random.randn(self.n_nodes, self.dim) * 0.5
        
        # Centering constraint: J_n Z = Z
        self.Jn = np.eye(self.n_nodes) - np.ones((self.n_nodes, self.n_nodes)) / self.n_nodes
        self.Z = self.Jn @ self.Z
        
        if self.model_type == 'separate':
            # Separate latent polar variables
            self.v = np.random.randn(self.n_nodes) * 0.3
        else:
            # Joint model: v = Z w + gamma
            self.w = np.random.randn(self.dim) * 0.3
            self.gamma = np.random.randn() * 0.1
    
    def compute_edge_logits(self):
        """Compute edge existence logits: Δ_ij = α_i + α_j + z_i^T z_j"""
        alpha_matrix = self.alpha.reshape(-1, 1) + self.alpha.reshape(1, -1)
        inner_product = self.Z @ self.Z.T
        return alpha_matrix + inner_product
    
    def compute_sign_logits(self):
        """Compute sign assignment logits"""
        if self.model_type == 'separate':
            # η_ij = v_i v_j
            return np.outer(self.v, self.v)
        else:
            # Joint model: η_ij = (w^T z_i + γ)(w^T z_j + γ)
            v_values = self.Z @ self.w + self.gamma
            return np.outer(v_values, v_values)
    
    def negative_log_likelihood(self, params, edge_data, return_parts=False):
        """
        Compute negative log-likelihood for the balanced inner-product model
        """
        # Unpack parameters based on model type
        if self.model_type == 'separate':
            # params = [alpha, Z_flattened, v]
            alpha_size = self.n_nodes
            z_size = self.n_nodes * self.dim
            v_size = self.n_nodes
            
            self.alpha = params[:alpha_size]
            self.Z = params[alpha_size:alpha_size+z_size].reshape(self.n_nodes, self.dim)
            self.v = params[alpha_size+z_size:alpha_size+z_size+v_size]
            
            # Apply centering constraint
            self.Z = self.Jn @ self.Z
        else:
            # params = [alpha, Z_flattened, w, gamma]
            alpha_size = self.n_nodes
            z_size = self.n_nodes * self.dim
            w_size = self.dim
            
            self.alpha = params[:alpha_size]
            self.Z = params[alpha_size:alpha_size+z_size].reshape(self.n_nodes, self.dim)
            self.w = params[alpha_size+z_size:alpha_size+z_size+w_size]
            self.gamma = params[alpha_size+z_size+w_size]
            
            # Apply centering constraint
            self.Z = self.Jn @ self.Z
        
        # Extract edge data (observed edges only)
        edge_i = edge_data['From'].values
        edge_j = edge_data['To'].values
        edge_signs = edge_data['Sign'].values

        # Edge-only logits: Δ_ij = α_i + α_j + z_i^T z_j
        z_i = self.Z[edge_i]
        z_j = self.Z[edge_j]
        edge_logits = self.alpha[edge_i] + self.alpha[edge_j] + np.sum(z_i * z_j, axis=1)

        # Edge existence likelihood over observed edges
        edge_probs = sigmoid(edge_logits)
        edge_ll = np.sum(np.log(edge_probs + 1e-10))

        # Sign logits for observed edges
        if self.model_type == 'separate':
            sign_logits = self.v[edge_i] * self.v[edge_j]
        else:
            v_values = self.Z @ self.w + self.gamma
            sign_logits = v_values[edge_i] * v_values[edge_j]

        # Sign assignment likelihood (only for existing edges)
        mask = edge_signs != 0
        if np.any(mask):
            sign_probs_pos = sigmoid(sign_logits[mask])
            sign_ll = np.sum(
                np.where(edge_signs[mask] == 1,
                         np.log(sign_probs_pos + 1e-10),
                         np.log(1 - sign_probs_pos + 1e-10))
            )
        else:
            sign_ll = 0.0
        
        if return_parts:
            return -edge_ll, -sign_ll
        
        # For joint model, use weighted combination
        if self.model_type == 'joint':
            total_ll = (1 - self.lambda_weight) * edge_ll + self.lambda_weight * sign_ll
        else:
            total_ll = edge_ll + sign_ll
        
        return -total_ll
    
    def fit(self, train_edges, max_iter=50):
        """Fit the model using optimization"""
        print(f"\nTraining {self.name} ({self.model_type} model)...")
        
        self.initialize_parameters()
        
        # Pack parameters for optimization
        if self.model_type == 'separate':
            initial_params = np.concatenate([
                self.alpha,
                self.Z.flatten(),
                self.v
            ])
        else:
            initial_params = np.concatenate([
                self.alpha,
                self.Z.flatten(),
                self.w,
                [self.gamma]
            ])
        
        # Progress bar
        self.pbar = tqdm(total=max_iter, desc="  Optimizing", unit="iter")
        
        def callback(params):
            if self.pbar is not None:
                self.pbar.update(1)
        
        # Optimize
        # Wrap objective to display function evals in tqdm
        self.eval_count = 0
        def obj(params):
            val = self.negative_log_likelihood(params, train_edges)
            self.eval_count += 1
            if self.pbar is not None and (self.eval_count % 10 == 0):
                self.pbar.set_postfix_str(f"evals={self.eval_count}")
            return val

        result = minimize(
            obj,
            initial_params,
            args=(),
            method='L-BFGS-B',
            callback=callback,
            options={
                'maxiter': max_iter,
                'disp': False,
                'ftol': 1e-6,
                'gtol': 1e-5,
            }
        )
        
        self.pbar.close()
        
        # Unpack final parameters
        if self.model_type == 'separate':
            alpha_size = self.n_nodes
            z_size = self.n_nodes * self.dim
            self.alpha = result.x[:alpha_size]
            self.Z = result.x[alpha_size:alpha_size+z_size].reshape(self.n_nodes, self.dim)
            self.v = result.x[alpha_size+z_size:alpha_size+z_size+self.n_nodes]
        else:
            alpha_size = self.n_nodes
            z_size = self.n_nodes * self.dim
            w_size = self.dim
            self.alpha = result.x[:alpha_size]
            self.Z = result.x[alpha_size:alpha_size+z_size].reshape(self.n_nodes, self.dim)
            self.w = result.x[alpha_size+z_size:alpha_size+z_size+w_size]
            self.gamma = result.x[alpha_size+z_size+w_size]
        
        # Apply final centering
        self.Z = self.Jn @ self.Z
        
        print(f"  Optimization completed. Final loss: {result.fun:.2f}")
        print(f"  Iterations: {result.nit}")
        
        return result
    
    def predict_proba(self, edges_df):
        """Predict probabilities for edges"""
        edge_i = edges_df['From'].values
        edge_j = edges_df['To'].values
        edge_signs = edges_df['Sign'].values
        
        # Compute logits
        edge_logits = self.compute_edge_logits()
        sign_logits = self.compute_sign_logits()
        
        # Edge existence probabilities
        edge_probs = sigmoid(edge_logits[edge_i, edge_j])
        
        # Sign probabilities (conditional on edge existence)
        sign_probs_pos = sigmoid(sign_logits[edge_i, edge_j])
        
        # Joint probabilities
        prob_pos_joint = edge_probs * sign_probs_pos
        prob_neg_joint = edge_probs * (1 - sign_probs_pos)
        prob_no_edge = 1 - edge_probs
        
        # Normalize to get conditional probabilities
        total = prob_pos_joint + prob_neg_joint + 1e-10
        prob_pos_cond = prob_pos_joint / total
        prob_neg_cond = prob_neg_joint / total
        
        return pd.DataFrame({
            'prob_pos': prob_pos_cond,
            'prob_neg': prob_neg_cond,
            'prob_pos_joint': prob_pos_joint,
            'prob_neg_joint': prob_neg_joint,
            'prob_no_edge': prob_no_edge,
            'true_sign': edge_signs
        })
    
    def evaluate(self, test_edges):
        """Evaluate model performance"""
        preds = self.predict_proba(test_edges)
        
        # For existing edges, predict sign
        existing_mask = preds['true_sign'] != 0
        if np.any(existing_mask):
            y_true_sign = (preds['true_sign'][existing_mask] == 1).astype(int)
            y_pred_sign = (preds['prob_pos'][existing_mask] > preds['prob_neg'][existing_mask]).astype(int)
            sign_accuracy = np.mean(y_true_sign == y_pred_sign)
            
            # AUC for sign prediction
            try:
                auc_sign = roc_auc_score(y_true_sign, preds['prob_pos'][existing_mask])
            except:
                auc_sign = 0.5
        else:
            sign_accuracy = 0.5
            auc_sign = 0.5
        
        # For edge prediction (existence)
        y_true_edge = (preds['true_sign'] != 0).astype(int)
        edge_probs = 1 - preds['prob_no_edge']
        try:
            auc_edge = roc_auc_score(y_true_edge, edge_probs)
        except:
            auc_edge = 0.5
        
        return auc_edge, auc_sign, sign_accuracy
    
    def get_balance_statistics(self, edges_df):
        """Compute balance theory statistics"""
        edge_i = edges_df['From'].values
        edge_j = edges_df['To'].values
        edge_signs = edges_df['Sign'].values
        
        # Count balanced and unbalanced triangles
        balanced_triads = 0
        unbalanced_triads = 0
        
        # For efficiency, sample some triads
        n_samples = min(1000, len(edge_i))
        sample_indices = np.random.choice(len(edge_i), n_samples, replace=False)
        
        for idx in sample_indices:
            i, j, sign_ij = edge_i[idx], edge_j[idx], edge_signs[idx]
            if sign_ij == 0:
                continue
                
            # Find common neighbors
            neighbors_i = set(edge_i[(edge_j == i) & (edge_signs != 0)]) | set(edge_j[(edge_i == i) & (edge_signs != 0)])
            neighbors_j = set(edge_i[(edge_j == j) & (edge_signs != 0)]) | set(edge_j[(edge_i == j) & (edge_signs != 0)])
            common_neighbors = neighbors_i & neighbors_j
            
            for k in list(common_neighbors)[:10]:  # Limit for efficiency
                # Get signs for edges (i,k) and (j,k)
                sign_ik = self._get_edge_sign(edges_df, i, k)
                sign_jk = self._get_edge_sign(edges_df, j, k)
                
                if sign_ik != 0 and sign_jk != 0:
                    triad_product = sign_ij * sign_ik * sign_jk
                    if triad_product > 0:
                        balanced_triads += 1
                    else:
                        unbalanced_triads += 1
        
        total_triads = balanced_triads + unbalanced_triads
        if total_triads > 0:
            balance_ratio = balanced_triads / total_triads
        else:
            balance_ratio = 0.5  # Neutral
        
        return balance_ratio, balanced_triads, unbalanced_triads
    
    def _get_edge_sign(self, edges_df, i, j):
        """Get sign of edge between i and j"""
        mask = ((edges_df['From'] == i) & (edges_df['To'] == j)) | \
               ((edges_df['From'] == j) & (edges_df['To'] == i))
        if np.any(mask):
            return edges_df[mask]['Sign'].iloc[0]
        return 0

# ========================================
# TRAIN MODELS AND COMPARE
# ========================================

print("\n" + "="*60)
print("TRAINING BALANCED INNER-PRODUCT MODELS")
print("="*60)

models = [
    BalancedInnerProductModel(N_NODES, DIM, model_type='separate', name="Separate Inner-Product"),
    BalancedInnerProductModel(N_NODES, DIM, model_type='joint', lambda_weight=0.3, name="Joint Inner-Product (λ=0.3)"),
    BalancedInnerProductModel(N_NODES, DIM, model_type='joint', lambda_weight=0.5, name="Joint Inner-Product (λ=0.5)"),
    BalancedInnerProductModel(N_NODES, DIM, model_type='joint', lambda_weight=0.7, name="Joint Inner-Product (λ=0.7)")
]

results = []
balance_stats = []

import time

for idx, model in enumerate(models, 1):
    print(f"\n[{idx}/{len(models)}] {model.name}")
    print("-" * 60)
    
    # Train model
    start_time = time.time()
    model.fit(train_data, max_iter=30)
    train_time = time.time() - start_time
    
    # Evaluate
    print("  Evaluating on test set...")
    auc_edge, auc_sign, sign_accuracy = model.evaluate(test_data)
    
    # Compute balance statistics
    balance_ratio, balanced, unbalanced = model.get_balance_statistics(train_data)
    
    results.append({
        'Model': model.name,
        'AUC Edge': auc_edge,
        'AUC Sign': auc_sign,
        'Sign Accuracy': sign_accuracy,
        'Train Time (s)': train_time,
        'Balance Ratio': balance_ratio
    })
    
    balance_stats.append({
        'Model': model.name,
        'Balanced Triads': balanced,
        'Unbalanced Triads': unbalanced,
        'Balance Ratio': balance_ratio
    })
    
    print(f"  AUC Edge: {auc_edge:.4f}, AUC Sign: {auc_sign:.4f}")
    print(f"  Sign Accuracy: {sign_accuracy:.4f}, Balance Ratio: {balance_ratio:.4f}")
    print(f"  Training time: {train_time:.1f}s")

# Print results
print("\n" + "="*60)
print("RESULTS SUMMARY")
print("="*60)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

print("\n" + "="*60)
print("BALANCE THEORY STATISTICS")
print("="*60)
balance_df = pd.DataFrame(balance_stats)
print(balance_df.to_string(index=False))

# ========================================
# VISUALIZATION
# ========================================

print("\nGenerating visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
axes = axes.ravel()

for idx, (model, ax) in enumerate(zip(models, axes)):
    positions = model.Z
    
    # For visualization clarity, subsample if needed
    if N_NODES > 1000:
        sample_idx = np.random.choice(N_NODES, 1000, replace=False)
        viz_positions = positions[sample_idx]
        print(f"  Visualizing 1000/{N_NODES} nodes for {model.name}")
    else:
        viz_positions = positions
        sample_idx = np.arange(N_NODES)
    
    # Plot nodes
    ax.scatter(viz_positions[:, 0], viz_positions[:, 1], 
               alpha=0.7, s=30, c='lightblue', edgecolors='black', linewidth=0.5)
    
    # For joint models, plot the separating hyperplane
    if model.model_type == 'joint' and model.w is not None:
        # Create separating line based on w^T z + γ = 0
        x_range = np.linspace(viz_positions[:, 0].min(), viz_positions[:, 0].max(), 100)
        if abs(model.w[1]) > 1e-10:
            y_line = (-model.w[0] * x_range - model.gamma) / model.w[1]
            ax.plot(x_range, y_line, 'r--', linewidth=2, label='Separating hyperplane')
        ax.legend()
    
    # Sample edges for visualization
    sample_edges = train_data.sample(min(500, len(train_data)))
    
    for _, edge in sample_edges.iterrows():
        i, j, sign = int(edge['From']), int(edge['To']), edge['Sign']
        if i not in sample_idx or j not in sample_idx:
            continue
            
        viz_i = np.where(sample_idx == i)[0][0]
        viz_j = np.where(sample_idx == j)[0][0]
        
        x_coords = [viz_positions[viz_i, 0], viz_positions[viz_j, 0]]
        y_coords = [viz_positions[viz_i, 1], viz_positions[viz_j, 1]]
        
        if sign == 1:
            ax.plot(x_coords, y_coords, 'g-', alpha=0.2, linewidth=0.5)
        elif sign == -1:
            ax.plot(x_coords, y_coords, 'r-', alpha=0.2, linewidth=0.5)
    
    ax.set_title(f'{model.name}\nAUC Edge: {results[idx]["AUC Edge"]:.3f}, Sign: {results[idx]["AUC Sign"]:.3f}\nBalance: {results[idx]["Balance Ratio"]:.3f}',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Dimension 1')
    ax.set_ylabel('Dimension 2')
    ax.grid(True, alpha=0.3)

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='green', alpha=0.5, label='Friend link (+1)'),
    Patch(facecolor='red', alpha=0.5, label='Foe link (-1)'),
    Patch(facecolor='lightblue', edgecolor='black', label='Node')
]
fig.legend(handles=legend_elements, loc='lower center', ncol=3, fontsize=12)

plt.suptitle('Balanced Inner-Product Models for Signed Networks: Population-Level Balance', 
             fontsize=16, fontweight='bold', y=0.95)
plt.tight_layout()
os.makedirs('/Users/peidili/Desktop/capstone/assets', exist_ok=True)
plt.savefig('/Users/peidili/Desktop/capstone/assets/balanced_ipm_visualization.png', dpi=300, bbox_inches='tight')
print("Visualization saved to /Users/peidili/Desktop/capstone/assets/balanced_ipm_visualization.png")

# Save results
results_df.to_csv('/Users/peidili/Desktop/capstone/balanced_ipm_results.csv', index=False)
balance_df.to_csv('/Users/peidili/Desktop/capstone/balance_statistics.csv', index=False)
print("Results saved to CSV files")

plt.show()

print("\n" + "="*60)
print("THEORETICAL INTERPRETATION")
print("="*60)
print("Population-level balance: E[A_ij A_jk A_ki | triangle exists] > 0")
print("Joint model: v_i = w^T z_i + γ creates natural partition")
print("Separating hyperplane: w^T z + γ = 0 divides latent space")
print("Friends tend to be on same side, foes on opposite sides")
print("Balance ratio > 0.5 indicates structural balance")

best_model = results_df.loc[results_df['AUC Sign'].idxmax()]
print(f"\nBest model for sign prediction: {best_model['Model']} (AUC: {best_model['AUC Sign']:.4f})")

if any(results_df['Balance Ratio'] > 0.6):
    print("STRONG BALANCE EVIDENCE: Network exhibits significant structural balance!")
else:
    print("MODERATE BALANCE: Network shows some but not strong structural balance")

print("\nAnalysis complete!")

# ========================================
# ADDITIONAL: LATENT SPACE MODELS (distance-based)
# Match comparisons in lsm_implementation.py
# ========================================

print("\n" + "="*60)
print("TRAINING LATENT SPACE MODELS (Distance-based)")
print("="*60)

# Distance functions
def euclidean_distance(pos_i, pos_j):
    return np.linalg.norm(pos_i - pos_j)

def manhattan_distance(pos_i, pos_j):
    return np.sum(np.abs(pos_i - pos_j))

def chebyshev_distance(pos_i, pos_j):
    return np.max(np.abs(pos_i - pos_j))

def spherical_distance_vectorized(pos_i, pos_j):
    norms_i = np.linalg.norm(pos_i, axis=1, keepdims=True) + 1e-10
    norms_j = np.linalg.norm(pos_j, axis=1, keepdims=True) + 1e-10
    pos_i_norm = pos_i / norms_i
    pos_j_norm = pos_j / norms_j
    dot_products = np.sum(pos_i_norm * pos_j_norm, axis=1)
    dot_products = np.clip(dot_products, -1.0, 1.0)
    return np.arccos(dot_products)

def hyperbolic_distance_vectorized(pos_i, pos_j):
    norms_i = np.linalg.norm(pos_i, axis=1)
    norms_j = np.linalg.norm(pos_j, axis=1)
    mask_i = norms_i >= 0.99
    mask_j = norms_j >= 0.99
    if np.any(mask_i):
        pos_i[mask_i] = pos_i[mask_i] / norms_i[mask_i, np.newaxis] * 0.99
    if np.any(mask_j):
        pos_j[mask_j] = pos_j[mask_j] / norms_j[mask_j, np.newaxis] * 0.99
    diff_squared = np.sum((pos_i - pos_j) ** 2, axis=1)
    norm_i_sq = np.sum(pos_i ** 2, axis=1)
    norm_j_sq = np.sum(pos_j ** 2, axis=1)
    numerator = 2 * diff_squared
    denominator = (1 - norm_i_sq) * (1 - norm_j_sq) + 1e-10
    return np.arccosh(np.clip(1 + numerator / denominator, 1.0, None))


class SignedLSM:
    def __init__(self, n_nodes, dim=2, distance_name="euclidean", name="LSM"):
        self.n_nodes = n_nodes
        self.dim = dim
        self.distance_name = distance_name
        self.name = name
        self.positions = None
        self.alpha_pos = 0.0
        self.alpha_neg = 0.0
        self.pbar = None

    def initialize_positions(self):
        if 'hyperbolic' in self.name.lower():
            self.positions = np.random.randn(self.n_nodes, self.dim) * 0.3
        elif 'spherical' in self.name.lower():
            self.positions = np.random.randn(self.n_nodes, self.dim)
            self.positions = self.positions / (np.linalg.norm(self.positions, axis=1, keepdims=True) + 1e-10)
        else:
            self.positions = np.random.randn(self.n_nodes, self.dim) * 0.5
        self.alpha_pos = 0.0
        self.alpha_neg = 0.0

    def _vectorized_distances(self, pos_i, pos_j):
        if self.distance_name == 'euclidean':
            return np.linalg.norm(pos_i - pos_j, axis=1)
        if self.distance_name == 'manhattan':
            return np.sum(np.abs(pos_i - pos_j), axis=1)
        if self.distance_name == 'chebyshev':
            return np.max(np.abs(pos_i - pos_j), axis=1)
        if self.distance_name == 'spherical':
            return spherical_distance_vectorized(pos_i, pos_j)
        if self.distance_name == 'hyperbolic':
            return hyperbolic_distance_vectorized(pos_i.copy(), pos_j.copy())
        return np.linalg.norm(pos_i - pos_j, axis=1)

    def compute_neg_log_likelihood(self, params, edge_i, edge_j, edge_signs):
        positions = params[:-2].reshape(self.n_nodes, self.dim)
        alpha_pos = params[-2]
        alpha_neg = params[-1]
        pos_i = positions[edge_i]
        pos_j = positions[edge_j]
        distances = self._vectorized_distances(pos_i, pos_j)
        logit_pos = alpha_pos - distances
        logit_neg = alpha_neg + distances
        exp_pos = np.exp(np.clip(logit_pos, -20, 20))
        exp_neg = np.exp(np.clip(logit_neg, -20, 20))
        denom = 1 + exp_pos + exp_neg
        prob_pos = exp_pos / denom
        prob_neg = exp_neg / denom
        probs = np.where(edge_signs == 1, prob_pos, prob_neg)
        return -np.sum(np.log(probs + 1e-10))

    def fit(self, train_edges, max_iter=30):
        print(f"\nTraining {self.name}...")
        self.initialize_positions()
        edge_i = train_edges['From'].values
        edge_j = train_edges['To'].values
        edge_signs = train_edges['Sign'].values
        initial_params = np.concatenate([self.positions.flatten(), [self.alpha_pos, self.alpha_neg]])
        self.pbar = tqdm(total=max_iter, desc="  Optimizing", unit="iter")

        def obj(p):
            return self.compute_neg_log_likelihood(p, edge_i, edge_j, edge_signs)

        def cb(_):
            self.pbar.update(1)

        result = minimize(
            obj,
            initial_params,
            method='L-BFGS-B',
            callback=cb,
            options={'maxiter': max_iter, 'disp': False, 'ftol': 1e-6, 'gtol': 1e-5}
        )
        self.pbar.close()
        self.positions = result.x[:-2].reshape(self.n_nodes, self.dim)
        self.alpha_pos = result.x[-2]
        self.alpha_neg = result.x[-1]
        print(f"  Optimization completed. Final loss: {result.fun:.2f}")
        return result

    def evaluate(self, test_edges):
        edge_i = test_edges['From'].values
        edge_j = test_edges['To'].values
        y_true = (test_edges['Sign'].values == 1).astype(int)
        pos_i = self.positions[edge_i]
        pos_j = self.positions[edge_j]
        distances = self._vectorized_distances(pos_i, pos_j)
        logit_pos = self.alpha_pos - distances
        logit_neg = self.alpha_neg + distances
        exp_pos = np.exp(np.clip(logit_pos, -20, 20))
        exp_neg = np.exp(np.clip(logit_neg, -20, 20))
        denom = 1 + exp_pos + exp_neg
        prob_pos_uncond = exp_pos / denom
        prob_neg_uncond = exp_neg / denom
        from sklearn.metrics import roc_auc_score
        auc_pos = roc_auc_score(y_true, prob_pos_uncond)
        auc_neg = roc_auc_score(1 - y_true, prob_neg_uncond)
        pred_sign = (prob_pos_uncond > prob_neg_uncond).astype(int)
        acc = np.mean(pred_sign == y_true)
        return auc_pos, auc_neg, acc


# Define LSM variants
lsm_models = [
    ("Euclidean (L2)", 'euclidean'),
    ("Manhattan (L1)", 'manhattan'),
    ("Chebyshev (L∞)", 'chebyshev'),
    ("Spherical", 'spherical'),
    ("Hyperbolic (Poincaré)", 'hyperbolic'),
]

lsm_instances = [SignedLSM(N_NODES, DIM, dist_name, name) for name, dist_name in lsm_models]

lsm_results = []

import time as _time
for idx2, mdl in enumerate(lsm_instances, 1):
    print(f"\n[{idx2}/{len(lsm_instances)}] {mdl.name}")
    print("-" * 60)
    start_t = _time.time()
    # Fewer iters by default for speedy comparison when combined with balanced models
    mdl.fit(train_data, max_iter=20 if N_NODES >= 300 else 30)
    t_elapsed = _time.time() - start_t
    print("  Evaluating on test set...")
    auc_p, auc_n, acc = mdl.evaluate(test_data)
    lsm_results.append({
        'Model': mdl.name,
        'AUC (Friends)': auc_p,
        'AUC (Foes)': auc_n,
        'Test Acc': acc,
        'Train Time (s)': t_elapsed,
    })
    print(f"  AUC Friends: {auc_p:.4f}, AUC Foes: {auc_n:.4f}, Test Acc: {acc:.4f}")
    print(f"  Training time: {t_elapsed:.1f}s")

# Report and save
print("\n" + "="*60)
print("LSM RESULTS SUMMARY")
print("="*60)
lsm_results_df = pd.DataFrame(lsm_results)
print(lsm_results_df.to_string(index=False))

lsm_results_path = '/Users/peidili/Desktop/capstone/lsm_results_from_lmsmod.csv'
lsm_results_df.to_csv(lsm_results_path, index=False)
print(f"Results saved to {lsm_results_path}")