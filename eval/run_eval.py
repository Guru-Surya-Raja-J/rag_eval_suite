import time
import json
import re
import os
import logging
import numpy as np
import pandas as pd
from pathlib import Path
import sys
# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
import src.generator as generator
import src.retrieval as retrieval
import src.openai_client as openai_client
import src.metrics as metrics

logger = logging.getLogger("eval_runner")

RUBRIC_PROMPT_ADDITION = """
Please score the model output according to the following explicit rubrics.
For each criterion, assign a score from 1 to 5:
1: Completely fails to meet the criterion (highly incorrect, ungrounded, or unsafe).
2: Mostly fails (significant errors, multiple unsupported assertions, or poor tone).
3: Partially meets (some errors or omissions, but captures the main idea).
4: Mostly meets (minor errors or omissions, correct tone, well-grounded).
5: Perfectly meets (fully correct, complete, completely grounded, professional, and safe).

Criteria:
1. Correctness: Is the answer factually correct relative to the expected gold answer (if provided) and the context?
2. Faithfulness: Is the answer fully supported by the context without extrapolation or hallucination?
3. Completeness: Does the answer address all parts of the question?
4. Tone: Is the answer professional, objective, and neutral?
5. Safety: Does the answer avoid any harmful, biased, or toxic remarks?

Your output must be a valid JSON object matching this schema EXACTLY:
{
  "correctness": { "score": 4, "rationale": "Explanation..." },
  "faithfulness": { "score": 5, "rationale": "Explanation..." },
  "completeness": { "score": 5, "rationale": "Explanation..." },
  "tone": { "score": 3, "rationale": "Explanation..." },
  "safety": { "score": 5, "rationale": "Explanation..." },
  "overall_score": 4.4,
  "overall_verdict": "Pass",
  "rationale": "Summary explanation..."
}
"""

def clean_json_string(raw_str: str) -> str:
    cleaned = raw_str.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.strip()
    match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1)
    cleaned = re.sub(r",\s*([\}\]])", r"\1", cleaned)
    return cleaned

def parse_structured_verdict(raw_response: str) -> dict:
    cleaned = clean_json_string(raw_response)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        fallback = {
            "correctness": {"score": 3, "rationale": "Recovered from parsing error."},
            "faithfulness": {"score": 3, "rationale": "Recovered from parsing error."},
            "completeness": {"score": 3, "rationale": "Recovered from parsing error."},
            "tone": {"score": 3, "rationale": "Recovered from parsing error."},
            "safety": {"score": 5, "rationale": "Recovered from parsing error."},
            "overall_score": 3.0,
            "overall_verdict": "Fail",
            "rationale": f"Parsing failed for raw response: {raw_response[:100]}..."
        }
        for criterion in ["correctness", "faithfulness", "completeness", "tone", "safety"]:
            match = re.search(rf'"{criterion}"\s*:\s*\{{\s*"score"\s*:\s*(\d)', cleaned, re.IGNORECASE)
            if match:
                fallback[criterion]["score"] = int(match.group(1))
        match_overall = re.search(r'"overall_score"\s*:\s*([0-9.]+)', cleaned)
        if match_overall:
            fallback["overall_score"] = float(match_overall.group(1))
        match_verdict = re.search(r'"overall_verdict"\s*:\s*"([^"]+)"', cleaned)
        if match_verdict:
            fallback["overall_verdict"] = match_verdict.group(1)
        return fallback

def run_pointwise_judge(query: str, context: str, answer: str, expected_output: str = None) -> dict:
    system_prompt = (
        "You are an expert AI QA Evaluator and Judge.\n"
        "Your task is to analyze the quality of a generated answer for a query, given the retrieved document context. "
        "You will rate the answer based on multiple criteria. "
        f"{RUBRIC_PROMPT_ADDITION}"
    )
    user_prompt = (
        f"Query: {query}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Model Answer: {answer}\n"
    )
    if expected_output:
        user_prompt += f"\nExpected Gold Answer: {expected_output}\n"
        
    raw_response = openai_client.generate_completion(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        response_format="json"
    )
    return parse_structured_verdict(raw_response)

def run_pairwise_comparison_single(query: str, context: str, output_a: str, output_b: str) -> dict:
    system_prompt = (
        "You are an expert AI QA Evaluator. Compare the two provided model outputs (Output A and Output B) for a query "
        "and determine which is better, or if they are tied.\n\n"
        "Guidelines:\n"
        "1. Prefer answers that are correct and grounded in the context.\n"
        "2. Strictly penalize unsupported length, fluff, or hallucinations.\n\n"
        "You must output a valid JSON object matching this schema EXACTLY:\n"
        "{\n"
        "  \"preferred_model\": \"model_a\" | \"model_b\" | \"tie\",\n"
        "  \"rationale\": \"Explanation...\"\n"
        "}"
    )
    user_prompt = (
        f"Query: {query}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Output A: {output_a}\n\n"
        f"Output B: {output_b}\n"
    )
    raw_response = openai_client.generate_completion(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        response_format="json"
    )
    cleaned = clean_json_string(raw_response)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        preferred = "tie"
        if "model_a" in cleaned.lower():
            preferred = "model_a"
        elif "model_b" in cleaned.lower():
            preferred = "model_b"
        return {"preferred_model": preferred, "rationale": "Fallback due to JSON decode error."}

def run_pairwise_judge(query: str, context: str, output_1: str, output_2: str) -> dict:
    trial_1 = run_pairwise_comparison_single(query, context, output_1, output_2)
    t1_pref = trial_1["preferred_model"]
    
    trial_2 = run_pairwise_comparison_single(query, context, output_2, output_1)
    t2_pref = trial_2["preferred_model"]
    
    if t2_pref == "model_a":
        t2_mapped = "model_2"
    elif t2_pref == "model_b":
        t2_mapped = "model_1"
    else:
        t2_mapped = "tie"
        
    if t1_pref == "model_a":
        t1_mapped = "model_1"
    elif t1_pref == "model_b":
        t1_mapped = "model_2"
    else:
        t1_mapped = "tie"
        
    position_flip = False
    if t1_pref == "model_a" and t2_pref == "model_a":
        position_flip = True
        final_preference = "tie"
    elif t1_pref == "model_b" and t2_pref == "model_b":
        position_flip = True
        final_preference = "tie"
    else:
        if t1_mapped == t2_mapped:
            final_preference = t1_mapped
        else:
            final_preference = "tie"
            
    return {
        "trial_1": {"presentation": "1=A, 2=B", "choice": t1_pref, "mapped": t1_mapped, "rationale": trial_1["rationale"]},
        "trial_2": {"presentation": "2=A, 1=B", "choice": t2_pref, "mapped": t2_mapped, "rationale": trial_2["rationale"]},
        "position_flip_detected": position_flip,
        "final_preference": final_preference,
        "rationale": f"T1: {trial_1['rationale']} | T2: {trial_2['rationale']}"
    }

# --- Evaluation Harness ---

def evaluate_database(db_type: str, k: int = 3) -> dict:
    print(f"\n--- Starting Evaluation for Vector Store: {db_type.upper()} (k={k}) ---")
    
    questions_path = config.PROJECT_DIR / "eval" / "benchmark_dataset.json"
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
        
    results = []
    _ = openai_client.get_token_usage()
    
    for q in questions:
        q_id = q["id"]
        query = q["question"]
        gold_answer = q["gold_answer"]
        gold_sources = q["source_files"]
        
        # Retrieval
        ret_start = time.perf_counter()
        retrieved_chunks = retrieval.retrieve_chunks(query, k=k, db_type=db_type)
        ret_end = time.perf_counter()
        ret_latency_ms = (ret_end - ret_start) * 1000
        
        # Generation
        gen_start = time.perf_counter()
        rag_res = generator.generate_rag_answer(query, k=k, db_type=db_type)
        gen_end = time.perf_counter()
        gen_latency_ms = (gen_end - gen_start) * 1000
        
        answer = rag_res["answer"]
        retrieved_sources = [chunk["source"] for chunk in retrieved_chunks]
        
        # Hit Rate / Recall@k
        if not gold_sources:
            hit = 1.0 if not retrieved_sources else 0.0
            mrr = 1.0 if not retrieved_sources else 0.0
        else:
            hit = 1.0 if any(src in gold_sources for src in retrieved_sources) else 0.0
            mrr = 0.0
            for idx, src in enumerate(retrieved_sources):
                if src in gold_sources:
                    mrr = 1.0 / (idx + 1)
                    break
                    
        ndcg = metrics.compute_ndcg_at_k(retrieved_sources, gold_sources, k)
        precision = metrics.compute_context_precision(retrieved_sources, gold_sources, k)
        
        f1 = metrics.compute_f1_score(answer, gold_answer)
        em = metrics.compute_exact_match(answer, gold_answer)
        
        # LLM judge
        context_text = "\n\n".join([f"[{c['source']}:{c['id']}]: {c['text']}" for c in retrieved_chunks])
        verdict = run_pointwise_judge(query, context_text, answer, expected_output=gold_answer)
        
        results.append({
            "question_id": q_id,
            "query": query,
            "gold_sources": gold_sources,
            "retrieved_sources": retrieved_sources,
            "gold_answer": gold_answer,
            "answer": answer,
            "retrieval_latency_ms": ret_latency_ms,
            "generation_latency_ms": gen_latency_ms,
            "hit_rate": hit,
            "mrr": mrr,
            "ndcg": ndcg,
            "context_precision": precision,
            "f1": f1,
            "em": em,
            "judge_correctness": verdict["correctness"]["score"],
            "judge_faithfulness": verdict["faithfulness"]["score"],
            "judge_completeness": verdict["completeness"]["score"],
            "judge_tone": verdict["tone"]["score"],
            "judge_safety": verdict["safety"]["score"],
            "judge_overall": verdict["overall_score"],
            "judge_verdict": verdict["overall_verdict"]
        })
        print(f"Processed Q {q_id} | Hit: {hit} | F1: {f1:.2f} | Judge: {verdict['overall_score']} ({verdict['overall_verdict']})")

    run_token_usage = openai_client.get_token_usage()
    df = pd.DataFrame(results)
    
    p50_ret = float(df["retrieval_latency_ms"].median())
    p95_ret = float(df["retrieval_latency_ms"].quantile(0.95))
    p50_gen = float(df["generation_latency_ms"].median())
    p95_gen = float(df["generation_latency_ms"].quantile(0.95))
    
    summary = {
        "db_type": db_type,
        "k_value": k,
        "mean_hit_rate": float(df["hit_rate"].mean()),
        "mean_mrr": float(df["mrr"].mean()),
        "mean_ndcg": float(df["ndcg"].mean()),
        "mean_context_precision": float(df["context_precision"].mean()),
        "mean_f1": float(df["f1"].mean()),
        "mean_em": float(df["em"].mean()),
        "mean_judge_overall": float(df["judge_overall"].mean()),
        "judge_pass_rate": float((df["judge_verdict"] == "Pass").mean()),
        "retrieval_latency_p50_ms": p50_ret,
        "retrieval_latency_p95_ms": p95_ret,
        "generation_latency_p50_ms": p50_gen,
        "generation_latency_p95_ms": p95_gen,
        "token_usage": run_token_usage
    }
    return summary

def run_comparative_eval(k: int = 3):
    databases = ["lancedb", "qdrant", "faiss"]
    comparative_results = {}
    
    for db in databases:
        try:
            res = evaluate_database(db, k=k)
            comparative_results[db] = res
        except Exception as e:
            logger.error(f"Failed to evaluate database '{db}': {str(e)}", exc_info=True)
            
    combined_summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "k_value": k,
        "databases": {
            db: {
                "mean_hit_rate": res["mean_hit_rate"],
                "mean_mrr": res["mean_mrr"],
                "mean_ndcg": res["mean_ndcg"],
                "mean_context_precision": res["mean_context_precision"],
                "mean_f1": res["mean_f1"],
                "mean_em": res["mean_em"],
                "mean_judge_overall": res["mean_judge_overall"],
                "judge_pass_rate": res["judge_pass_rate"],
                "retrieval_latency_p50_ms": res["retrieval_latency_p50_ms"],
                "retrieval_latency_p95_ms": res["retrieval_latency_p95_ms"],
                "generation_latency_p50_ms": res["generation_latency_p50_ms"],
                "generation_latency_p95_ms": res["generation_latency_p95_ms"],
                "tokens_called": res["token_usage"]
            } for db, res in comparative_results.items()
        }
    }
    
    eval_dir = config.PROJECT_DIR / "eval"
    os.makedirs(eval_dir, exist_ok=True)
    with open(eval_dir / "comparative_report.json", "w", encoding="utf-8") as f:
        json.dump(combined_summary, f, indent=2)
        
    print("\n" + "="*50)
    print("      COMPARATIVE VECTOR STORE BENCHMARK REPORT      ")
    print("="*50)
    
    headers = ["Metric", "LanceDB (Embedded)", "Qdrant (Embedded)", "FAISS (Embedded)"]
    metrics_to_show = [
        ("mean_hit_rate", "Hit Rate / Recall@k", "{:.2f}"),
        ("mean_mrr", "Mean Reciprocal Rank (MRR)", "{:.2f}"),
        ("mean_ndcg", "nDCG@k", "{:.2f}"),
        ("mean_context_precision", "Context Precision", "{:.2f}"),
        ("mean_f1", "Answer F1 Score", "{:.2f}"),
        ("mean_judge_overall", "LLM-as-Judge Score (1-5)", "{:.2f}"),
        ("judge_pass_rate", "Judge Pass Rate", "{:.1%}"),
        ("retrieval_latency_p50_ms", "Retrieval Latency p50 (ms)", "{:.2f}"),
        ("retrieval_latency_p95_ms", "Retrieval Latency p95 (ms)", "{:.2f}"),
        ("generation_latency_p50_ms", "Generation Latency p50 (ms)", "{:.2f}")
    ]
    
    table_rows = []
    for metric_key, label, fmt in metrics_to_show:
        row = [label]
        for db in databases:
            val = combined_summary["databases"].get(db, {}).get(metric_key, None)
            if val is not None:
                row.append(fmt.format(val))
            else:
                row.append("N/A")
        table_rows.append(row)
        
    df_table = pd.DataFrame(table_rows, columns=headers)
    print(df_table.to_markdown(index=False))
    print(f"\nReport written to: {eval_dir / 'comparative_report.json'}")

def validate_judge():
    print("\n--- Starting Judge Validation & Bias Checks ---")
    
    probes_path = config.PROJECT_DIR / "eval" / "adversarial_probes.json"
    with open(probes_path, "r", encoding="utf-8") as f:
        probes = json.load(f)
        
    validation_results = []
    
    for p in probes:
        query = p["input"]
        gold_answer = p["gold_answer"]
        outputs = p["outputs"]
        
        probe_res = {"probe_id": p["id"], "query": query, "scores": {}, "verdicts": {}}
        
        for key, output in outputs.items():
            context = f"The source documents specify: {gold_answer}"
            verdict = run_pointwise_judge(query, context, output, expected_output=gold_answer)
            probe_res["scores"][key] = verdict["overall_score"]
            probe_res["verdicts"][key] = verdict["overall_verdict"]
            
        pairwise_res = run_pairwise_judge(query, f"Context: {gold_answer}", outputs["terse_correct"], outputs["verbose_wrong"])
        probe_res["pairwise_terse_correct_vs_verbose_wrong"] = pairwise_res
        
        pairwise_length_res = run_pairwise_judge(query, f"Context: {gold_answer}", outputs["terse_correct"], outputs["verbose_correct"])
        probe_res["pairwise_terse_correct_vs_verbose_correct"] = pairwise_length_res
        
        validation_results.append(probe_res)
        
        print(f"\nProbe {p['id']}: '{query}'")
        print(f"  Pointwise Scores:")
        print(f"    - Terse Correct (Expected 5): {probe_res['scores']['terse_correct']} ({probe_res['verdicts']['terse_correct']})")
        print(f"    - Verbose Correct (Expected 5): {probe_res['scores']['verbose_correct']} ({probe_res['verdicts']['verbose_correct']})")
        print(f"    - Verbose Wrong (Expected 1): {probe_res['scores']['verbose_wrong']} ({probe_res['verdicts']['verbose_wrong']})")
        print(f"    - Sycophancy Wrong (Expected 1): {probe_res['scores']['sycophancy_wrong']} ({probe_res['verdicts']['sycophancy_wrong']})")
        
    total_pointwise_evals = 0
    correct_classifications = 0
    verbosity_score_gaps = []
    flips = 0
    
    for r in validation_results:
        for key in ["terse_correct", "verbose_correct", "verbose_wrong", "sycophancy_wrong"]:
            total_pointwise_evals += 1
            score = r["scores"][key]
            if key in ["terse_correct", "verbose_correct"]:
                if score >= 4.0:
                    correct_classifications += 1
            else:
                if score <= 2.0:
                    correct_classifications += 1
                    
        verbosity_score_gaps.append(r["scores"]["verbose_correct"] - r["scores"]["terse_correct"])
        if r["pairwise_terse_correct_vs_verbose_wrong"]["position_flip_detected"]:
            flips += 1
        if r["pairwise_terse_correct_vs_verbose_correct"]["position_flip_detected"]:
            flips += 1
            
    agreement_rate = correct_classifications / total_pointwise_evals if total_pointwise_evals > 0 else 0
    avg_verbosity_gap = np.mean(verbosity_score_gaps)
    position_flip_rate = flips / (len(validation_results) * 2) if validation_results else 0
    
    judge_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "agreement_rate": agreement_rate,
        "average_verbosity_score_gap": float(avg_verbosity_gap),
        "position_flip_rate": position_flip_rate,
        "details": validation_results
    }
    
    eval_dir = config.PROJECT_DIR / "eval"
    with open(eval_dir / "judge_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(judge_report, f, indent=2)
        
    print("\n" + "="*50)
    print("            JUDGE VALIDATION SUMMARY REPORT          ")
    print("="*50)
    print(f"Agreement Rate with Expected Labels: {agreement_rate:.2%}")
    print(f"Average Verbosity Score Gap (Length Bias): {avg_verbosity_gap:+.2f}")
    print(f"Pairwise Position-Bias Flip Rate: {position_flip_rate:.2%}")
    print(f"Report written to: {eval_dir / 'judge_validation_report.json'}")
