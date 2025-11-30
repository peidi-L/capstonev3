Of course. Based on our entire discussion, here is a full, step-by-step roadmap for this thesis project. This plan integrates the core comparison of geometries (Euclidean, Spherical, Hyperbolic) with the more nuanced comparison of distance metrics within Euclidean space (Euclidean, Manhattan, Chebyshev).

***

### **Thesis Title:** *The Shape of Antagonism: A Comparative Analysis of Geometries and Distance Metrics in Latent Space Models for Signed Social Networks*

---

### **Phase 0: Foundations & Literature Review (Weeks 1-3)**

**Objective:** Understand the theoretical background and set up your technical environment.

1.  **Literature Review:**
    * **Latent Space Models:** Read the foundational paper by Hoff, Raftery, and Handcock (2002). Understand how network ties are modeled as a function of distance.
    * **Signed Networks:** Research models specifically for networks with positive and negative ties. Look for papers that use the two-part logit model we discussed.
    * **Non-Euclidean Geometries:** Study the properties of Spherical and Hyperbolic spaces, focusing on their distance metrics and why they are used in network science. Look into work by researchers like Dmitri Krioukov on hyperbolic embeddings.
    * **Distance Metrics:** Read up on $L_p$ norms, specifically $L_1$ (Manhattan), $L_2$ (Euclidean), and $L_\infty$ (Chebyshev) distances and their different geometric interpretations.

2.  **Tool Setup:**
    * Set up a Python environment (e.g., using Anaconda).
    * Install necessary libraries: `pandas` for data manipulation, `numpy` for numerical operations, `scipy` for optimization (`scipy.optimize.minimize`), and `matplotlib`/`seaborn` for plotting.

---

### **Phase 1: Data Acquisition & Preparation (Week 4)**

**Objective:** Get and prepare the Slashdot dataset for modeling.

1.  **Download:** Obtain the **`soc-sign-Slashdot0902.txt`** dataset from the Stanford Network Analysis Project (SNAP).
2.  **Parse:** Write a script to load the three-column data (`FromNodeId`, `ToNodeId`, `Sign`) into a Pandas DataFrame.
3.  **Create Train/Test Split:** Randomly select 85% of the "friend" links (+1) and 85% of the "foe" links (-1) to be your **training set**. The remaining 15% of links will be your **test set**, which you will hide from the model to evaluate its predictive power later.

---

### **Phase 2: Model Implementation (Weeks 5-8)**

**Objective:** Build the core signed Latent Space Model framework and the different distance functions. This is the most code-intensive phase.

1.  **Implement the Core Likelihood Function:**
    * Write a Python function that calculates the total log-likelihood of the network given a set of node coordinates.
    * This function will iterate through all pairs of nodes in your training set. For each pair, it will calculate the probability of a friend link, a foe link, and no link based on the two equations we discussed:
        * $\log\left(\frac{P(link=+1)}{P(link=0)}\right) = \alpha_+ - d(i, j)$
        * $\log\left(\frac{P(link=-1)}{P(link=0)}\right) = \alpha_- + d(i, j)$
    * This function needs to take the node coordinates and the distance function `d` as inputs, making it modular.

2.  **Implement the Pluggable Distance Modules:**
    * Write separate Python functions for each of the five distance calculations. Each function will take two coordinate vectors and return a single distance value.
    * **In Euclidean Space:**
        1.  **Euclidean ($L_2$):** `d = np.linalg.norm(pos_i - pos_j)`
        2.  **Manhattan ($L_1$):** `d = np.sum(np.abs(pos_i - pos_j))` (City block distance)
        3.  **Chebyshev ($L_\infty$):** `d = np.max(np.abs(pos_i - pos_j))` (Chessboard king's move distance)
    * **In Non-Euclidean Spaces:**
        4.  **Spherical:** Implement the great-circle distance formula. Remember to constrain the coordinates to lie on the surface of a sphere.
        5.  **Hyperbolic:** Implement the geodesic distance formula in the Poincaré disk model. This is the most challenging and may require a specialized library or careful implementation from a textbook.

---

### **Phase 3: Running the Experiments (Weeks 9-10)**

**Objective:** Train each of the five models to find the optimal coordinates for all users.

1.  **Initialize Coordinates:** For each model, start by assigning every user a random position in the corresponding 2D space.
2.  **Optimization Loop:** For each of the five distance/geometry combinations:
    * Use an optimizer, like `scipy.optimize.minimize`, to find the set of user coordinates that **maximizes** the log-likelihood function from Phase 2 on the **training data**.
    * This is the "learning" process where the model arranges the nodes.
3.  **Store Results:** Save the final, optimized coordinates for every user from each of the five models. You will now have five different "social maps."

---

### **Phase 4: Analysis & Evaluation (Weeks 11-12)**

**Objective:** Compare the performance of the five models and interpret the results.

1.  **Quantitative Evaluation (Link Prediction):**
    * For each of your five trained models, use the learned coordinates to calculate the probability of the links in your hidden **test set**.
    * Calculate the **AUC (Area Under the Curve)** score for predicting "friend" links and, separately, for predicting "foe" links.
    * Create a table comparing the AUC scores across all five models. Your hypothesis predicts the Spherical model will have the highest AUC for foe prediction.

2.  **Qualitative Evaluation (Visualization):**
    * For each model, create a 2D scatter plot of the learned user coordinates.
    * Pick a few prominent users who have many "foes." Plot them and their foes on the map.
    * **Analyze the maps:** Does the Spherical model place foes at antipodal positions?  Does the Manhattan map look more grid-like? Does the Hyperbolic map show a clear core and periphery?

---

### **Phase 5: Interpretation & Thesis Write-up (Weeks 13-16)**

**Objective:** Synthesize your findings into a coherent thesis document.

1.  **Structure Your Thesis:**
    * **Introduction:** Motivate the problem of modeling antagonism and state your research question and hypotheses.
    * **Background:** Explain LSMs, signed networks, and the properties of the different geometries/metrics.
    * **Methodology:** Detail the roadmap you followed (Phases 1-4).
    * **Results:** Present your AUC comparison table and your visualizations.
    * **Discussion:** This is the most important part. Interpret your results. Which model performed best and why? What does the geometry of the best model tell us about the "shape" of social antagonism on Slashdot? Did the alternative Euclidean distances (Manhattan, Chebyshev) offer any advantage?
    * **Conclusion:** Summarize your findings and suggest directions for future work.