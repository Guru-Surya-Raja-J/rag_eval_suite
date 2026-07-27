import re
import config
import src.retrieval as retrieval
import src.openai_client as openai_client

def generate_rag_answer(query: str, k: int = 3, filters: dict = None, db_type: str = None) -> dict:
    """
    Retrieves relevant chunks and generates a grounded LLM answer citing sources.
    Handles 'no relevant context' scenarios gracefully.
    """
    if db_type is None:
        db_type = config.RAG_DB_TYPE
        
    # Retrieve top-k chunks
    retrieved_chunks = retrieval.retrieve_chunks(query, k=k, filters=filters, db_type=db_type)
    
    # Check if we have any retrieved context
    if not retrieved_chunks:
        return {
            "query": query,
            "answer": "I do not have enough relevant context to answer.",
            "retrieved_chunks": [],
            "citations": []
        }
        
    # Build context string for the prompt
    context_str = ""
    for r in retrieved_chunks:
        context_str += f"<source: {r['source']}, id: {r['id']}>\n{r['text']}\n</source>\n\n"
        
    # Define the strict system prompt
    system_prompt = (
        "You are an AI assistant answering questions about the SecOps Cloud Platform based on a technical document corpus.\n"
        "You must answer the user's question using ONLY the provided document chunks above. Do not extrapolate, assume, or use external knowledge.\n\n"
        "Guidelines:\n"
        "1. For any claim you make that is supported by a chunk, you MUST append a citation at the end of the sentence. "
        "The citation format MUST be: [source_filename:chunk_id] (exactly matching the source and id fields in the XML tags, for example: [architecture.md:5d2a9]).\n"
        "2. Do not combine multiple citations into a single block unless they actually support the same claim. "
        "Example: 'Access tokens expire in 15 minutes [architecture.md:123a].'\n"
        "3. If the provided document chunks do not contain the facts necessary to answer the question, you MUST answer exactly: "
        "'I do not have enough relevant context to answer.' Do not attempt to guess or output anything else."
    )
    
    user_prompt = f"Context chunks:\n{context_str}\nQuestion: {query}"
    
    # Generate completion
    answer = openai_client.generate_completion(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0
    )
    
    # Post-process answer
    standardized_answer = answer.strip()
    if "i do not have enough relevant context" in standardized_answer.lower():
        standardized_answer = "I do not have enough relevant context to answer."
        
    # Extract cited chunk IDs from the generated answer to verify citations
    citations = list(set(re.findall(r"\[([^\]]+):([0-9a-fA-F]+)\]", standardized_answer)))
    formatted_citations = [{"source": c[0], "id": c[1]} for c in citations]
    
    return {
        "query": query,
        "answer": standardized_answer,
        "retrieved_chunks": retrieved_chunks,
        "citations": formatted_citations
    }
