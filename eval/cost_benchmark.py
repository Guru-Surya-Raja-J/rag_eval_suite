import sys
import os
import json
import pandas as pd
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config

def run_cost_analysis(queries_per_month: int = 10000):
    scales = [100000, 1000000, 10000000]
    dimension = 1536
    record_size_kb = 12.0
    s3_rate_per_gb = 0.023
    
    seconds_per_query = 0.2
    lambda_rate_per_sec = 0.0000166667 * 2.0
    compute_cost_per_query = seconds_per_query * lambda_rate_per_sec
    monthly_compute_cost = queries_per_month * compute_cost_per_query
    
    comparison_data = []
    
    for scale in scales:
        size_gb = (scale * record_size_kb) / (1024 * 1024)
        lancedb_storage = size_gb * s3_rate_per_gb
        lancedb_compute = monthly_compute_cost
        lancedb_total = lancedb_storage + lancedb_compute
        
        if scale == 100000:
            managed_pinecone = 70.00
            managed_qdrant = 45.00
        elif scale == 1000000:
            managed_pinecone = 140.00
            managed_qdrant = 90.00
        else: # 10M
            managed_pinecone = 840.00
            managed_qdrant = 720.00
            
        savings_vs_pinecone = managed_pinecone - lancedb_total
        savings_percent = (savings_vs_pinecone / managed_pinecone) * 100
        
        comparison_data.append({
            "Scale (Vectors)": f"{scale:,}",
            "Data Size (GB)": f"{size_gb:.2f} GB",
            "LanceDB Storage (S3)": f"${lancedb_storage:.3f}",
            "LanceDB Compute (Lambda)": f"${lancedb_compute:.3f}",
            "LanceDB Total Cost": f"${lancedb_total:.2f}",
            "Pinecone (Always-on)": f"${managed_pinecone:.2f}",
            "Qdrant Cloud (Always-on)": f"${managed_qdrant:.2f}",
            "Monthly Savings ($)": f"${savings_vs_pinecone:.2f}",
            "Savings (%)": f"{savings_percent:.2f}%"
        })
        
    df = pd.DataFrame(comparison_data)
    
    print("\n" + "="*70)
    print(f"   MONTHLY VECTOR STORE COST ANALYSIS (Queries/Month = {queries_per_month:,})   ")
    print("="*70)
    print(df.to_markdown(index=False))
    
    # Save comparison data to JSON in eval directory
    eval_dir = config.PROJECT_DIR / "eval"
    os.makedirs(eval_dir, exist_ok=True)
    with open(eval_dir / "cost_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_data, f, indent=2)
        
    print(f"\nCost report saved to '{eval_dir / 'cost_comparison.json'}'")

if __name__ == "__main__":
    queries = 10000
    if len(sys.argv) > 1:
        try:
            queries = int(sys.argv[1])
        except ValueError:
            pass
    run_cost_analysis(queries)
