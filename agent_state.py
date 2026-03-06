from typing import TypedDict, List

class AgentState(TypedDict):
    question: str
    rewritten_question: str
    documents: List[str]
    generation: str
    retrieval_needed: bool
    relevance_score: str
    attempts: int
    chat_history: List[dict]   # NEW: stores past Q&A
    memory_context: str        # NEW: relevant past answers
    subject: str               # NEW: detected subject