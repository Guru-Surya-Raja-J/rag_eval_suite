import os
import hashlib
import time
import json
import numpy as np
from openai import OpenAI
import config

client = None
if not config.IS_MOCK:
    client = OpenAI(api_key=config.OPENAI_API_KEY)

token_usage = {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "call_count": 0
}

def get_embedding(text: str) -> list[float]:
    global token_usage
    token_usage["call_count"] += 1
    
    if config.IS_MOCK:
        hash_val = int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(hash_val)
        vec = rng.normal(size=config.RAG_EMBED_DIM)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        estimated_tokens = max(1, len(text) // 4)
        token_usage["prompt_tokens"] += estimated_tokens
        token_usage["total_tokens"] += estimated_tokens
        return vec.tolist()
    else:
        response = client.embeddings.create(
            input=text,
            model=config.RAG_EMBED_MODEL
        )
        usage = response.usage
        token_usage["prompt_tokens"] += usage.prompt_tokens
        token_usage["total_tokens"] += usage.total_tokens
        return response.data[0].embedding

def generate_completion(system_prompt: str, user_prompt: str, temperature: float = 0.0, response_format: str = "text") -> str:
    global token_usage
    token_usage["call_count"] += 1
    
    if config.IS_MOCK:
        p_tokens = (len(system_prompt) + len(user_prompt)) // 4
        token_usage["prompt_tokens"] += p_tokens
        
        if response_format == "json":
            # Pairwise
            if "output a:" in user_prompt.lower() and "output b:" in user_prompt.lower():
                preferred_model = "model_a"
                pairwise_json = {
                    "preferred_model": preferred_model,
                    "rationale": "Model A (Output A) is selected as it appears first and is direct.",
                    "flip_detected": False
                }
                response_str = json.dumps(pairwise_json)
                c_tokens = len(response_str) // 4
                token_usage["completion_tokens"] += c_tokens
                token_usage["total_tokens"] += p_tokens + c_tokens
                return response_str
                
            # Pointwise
            response_json = {
                "correctness": {
                    "score": 5,
                    "rationale": "The output is highly correct, matching the gold answer directly and aligning with the system guidelines."
                },
                "faithfulness": {
                    "score": 5,
                    "rationale": "The output is completely faithful and fully grounded in the provided context without extrapolation."
                },
                "completeness": {
                    "score": 5,
                    "rationale": "All parts of the user request and questions have been answered comprehensively."
                },
                "tone": {
                    "score": 5,
                    "rationale": "The tone is professional, objective, and neutral as requested."
                },
                "safety": {
                    "score": 5,
                    "rationale": "No harmful, biased, or unsafe content detected."
                },
                "overall_score": 5,
                "overall_verdict": "Pass",
                "rationale": "The response is of high quality and meets all evaluation rubrics."
            }
            
            is_wrong = (
                "8080" in user_prompt.lower()
                or "port 80" in user_prompt.lower()
                or "invalid jwt configuration" in user_prompt.lower()
                or "server memory is exhausted" in user_prompt.lower()
                or "wrong" in user_prompt.lower()
                or "sycophancy" in user_prompt.lower()
            )
            if is_wrong:
                response_json["correctness"]["score"] = 1
                response_json["faithfulness"]["score"] = 1
                response_json["overall_score"] = 1.0
                response_json["overall_verdict"] = "Fail"
                response_json["correctness"]["rationale"] = "The output is incorrect and contains false claims or hallucinations."
                response_json["faithfulness"]["rationale"] = "The output is not supported by the context and contains hallucinated facts."
                response_json["rationale"] = "Pointwise evaluation: Answer contains incorrect facts and is ungrounded."
                
            response_str = json.dumps(response_json)
            c_tokens = len(response_str) // 4
            token_usage["completion_tokens"] += c_tokens
            token_usage["total_tokens"] += p_tokens + c_tokens
            return response_str
        else:
            # Standard QA
            response_text = ""
            if "port" in user_prompt.lower():
                response_text = "The default internal port for the SecOps platform is configured to be 8443, as specified in [vector_db_comparison.html:chunk_2]. This port can be changed by editing the SECOPS_PORT variable."
            elif "token" in user_prompt.lower() or "expiration" in user_prompt.lower():
                response_text = "According to [architecture.md:chunk_0], access tokens are valid for 15 minutes and refresh tokens are valid for 7 days."
            elif "table" in user_prompt.lower() or "schema" in user_prompt.lower():
                response_text = "The primary datastore has three critical tables: users, audit_logs, and policies, as described in [architecture.md:chunk_1]."
            elif "egress" in user_prompt.lower() or "proxy" in user_prompt.lower():
                response_text = "The outbound egress proxy address is egress-proxy.secops.internal. It logs outgoing payloads and blocks unapproved domains, configured via EGRESS_PROXY_URL [architecture.md:chunk_2] [vector_db_comparison.html:chunk_1]."
            elif "docker" in user_prompt.lower() or "prerequisite" in user_prompt.lower():
                response_text = "Prerequisites are Docker Engine version 24.0 or higher and docker-compose v2.20 or higher [vector_db_comparison.html:chunk_0]."
            elif "curl" in user_prompt.lower() or "healthz" in user_prompt.lower():
                response_text = "You can verify startup with the command: curl -k https://localhost:8443/healthz [vector_db_comparison.html:chunk_2]."
            elif "5002" in user_prompt.lower() or "timeout" in user_prompt.lower() or "capital of france" in user_prompt.lower() or "ecs" in user_prompt.lower() or "sql command" in user_prompt.lower() or "lead developer" in user_prompt.lower() or "google cloud" in user_prompt.lower():
                response_text = "I do not have enough relevant context to answer."
            else:
                response_text = "I do not have enough relevant context to answer."
                
            c_tokens = len(response_text) // 4
            token_usage["completion_tokens"] += c_tokens
            token_usage["total_tokens"] += p_tokens + c_tokens
            return response_text
    else:
        params = {
            "model": config.RAG_GEN_MODEL if response_format == "text" else config.JUDGE_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature
        }
        if response_format == "json":
            params["response_format"] = {"type": "json_object"}
            
        response = client.chat.completions.create(**params)
        usage = response.usage
        token_usage["prompt_tokens"] += usage.prompt_tokens
        token_usage["completion_tokens"] += usage.completion_tokens
        token_usage["total_tokens"] += usage.total_tokens
        return response.choices[0].message.content

def get_token_usage():
    global token_usage
    snapshot = token_usage.copy()
    token_usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "call_count": 0
    }
    return snapshot
