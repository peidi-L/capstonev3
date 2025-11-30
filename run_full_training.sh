#!/bin/bash
# Script to run full LSM training with 5000 nodes
# Expected runtime: ~2 hours

cd /home/alienware3/Documents/lsm

echo "======================================================================"
echo "FULL LSM TRAINING - Publication Quality"
echo "======================================================================"
echo "Configuration: 5000 most active nodes (~250k edges)"
echo "Expected runtime: ~2 hours"
echo "Started at: $(date)"
echo ""

# Activate conda environment and run
conda activate lsm_env
python3 lsm_implementation.py 2>&1 | tee lsm_full_training_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "Completed at: $(date)"
echo "Results saved to:"
echo "  - lsm_visualization.png"
echo "  - lsm_results.csv"
echo "  - lsm_full_training_*.log"

