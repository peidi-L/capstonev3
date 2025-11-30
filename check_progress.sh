#!/bin/bash
# Quick script to check training progress

echo "======================================================================"
echo "LSM Training Progress Check"
echo "======================================================================"
echo ""

# Check if process is running
if ps aux | grep -q "[p]ython3 lsm_implementation.py"; then
    echo "✅ Training is RUNNING"
    ps aux | grep "[p]ython3 lsm_implementation.py" | awk '{print "   PID: "$2", CPU: "$3"%, MEM: "$4"%, Runtime: "$10}'
    echo ""
else
    echo "❌ Training is NOT running"
    echo ""
fi

# Check intermediate results
if [ -f "lsm_results_intermediate.csv" ]; then
    echo "📊 Intermediate Results:"
    echo "----------------------------------------"
    cat lsm_results_intermediate.csv
    echo ""
    echo "Models completed: $(tail -n +2 lsm_results_intermediate.csv | wc -l) / 5"
else
    echo "⏳ No results yet (still loading data or training first model)"
fi

echo ""
echo "======================================================================"

