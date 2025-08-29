from typing import List, Dict, Tuple

def build_prompt(question: str, contexts: List[Dict]) -> str:
    header = (
        "You are StudyMate, an academic assistant. "
        "Answer the QUESTION strictly using the CONTEXT below. "
        "If the answer isn't present, say you don't know.\n\n"
    )
    ctx = "\n\n".join([f"[{i+1}] {c['text']}" for i, c in enumerate(contexts)])
    prompt = f"{header}CONTEXT:\n{ctx}\n\nQUESTION: {question}\nAnswer:"
    return prompt

def answer_question(question: str, retriever, llm_client) -> Tuple[str, List[Dict]]:
    contexts = retriever.retrieve(question, k=3)
    prompt = build_prompt(question, contexts)
    answer = llm_client.generate(prompt)
    return answer, contexts
