import re
import numpy as np

def clean_and_tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", "", text.lower())
    return cleaned.split()

def compute_f1_score(generated: str, gold: str) -> float:
    gen_tokens = clean_and_tokenize(generated)
    gold_tokens = clean_and_tokenize(gold)
    
    if not gen_tokens or not gold_tokens:
        return 1.0 if gen_tokens == gold_tokens else 0.0
        
    common = set(gen_tokens) & set(gold_tokens)
    num_same = sum(min(gen_tokens.count(w), gold_tokens.count(w)) for w in common)
    
    if num_same == 0:
        return 0.0
        
    precision = num_same / len(gen_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def compute_exact_match(generated: str, gold: str) -> float:
    return 1.0 if generated.strip().lower() == gold.strip().lower() else 0.0

def compute_ndcg_at_k(retrieved_sources: list[str], gold_sources: list[str], k: int) -> float:
    if not gold_sources:
        return 1.0 if not retrieved_sources else 0.0
        
    dcg = 0.0
    for idx, source in enumerate(retrieved_sources[:k]):
        rel = 1.0 if source in gold_sources else 0.0
        dcg += rel / np.log2(idx + 2)
        
    idcg = 0.0
    num_relevant = min(k, len(gold_sources))
    for idx in range(num_relevant):
        idcg += 1.0 / np.log2(idx + 2)
        
    if idcg == 0.0:
        return 0.0
        
    return dcg / idcg

def compute_context_precision(retrieved_sources: list[str], gold_sources: list[str], k: int) -> float:
    if not gold_sources:
        return 1.0 if not retrieved_sources else 0.0
        
    relevance = [1.0 if src in gold_sources else 0.0 for src in retrieved_sources[:k]]
    if sum(relevance) == 0:
        return 0.0
        
    precisions = []
    relevant_count = 0
    for idx, rel in enumerate(relevance):
        if rel == 1.0:
            relevant_count += 1
            precisions.append(relevant_count / (idx + 1))
            
    return sum(precisions) / len(precisions)
