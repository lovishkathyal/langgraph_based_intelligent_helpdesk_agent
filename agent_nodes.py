from transformers import pipeline
from memory_store import StudyMemory
from conversation_memory import ConversationMemory
from agent_state import AgentState

# Load GPT-2
pipe = pipeline(
    task="text-generation",
    model="gpt2",
    max_new_tokens=150,
    temperature=0.3,
    do_sample=True
)

# Knowledge base (FAISS)
study_memory = StudyMemory()

# Conversation memory (persists across questions)
conversation_memory = ConversationMemory()


def decide_retrieval(state: AgentState) -> AgentState:
    """Decide if retrieval is needed."""
    question = state["question"].lower().strip()
    greetings = ["hi", "hello", "hey", "thanks", "bye", "thank you"]

    if question in greetings:
        return {**state, "retrieval_needed": False, "attempts": 0}

    return {**state, "retrieval_needed": True, "attempts": 0}


def load_memory(state: AgentState) -> AgentState:
    """NEW: Load relevant past conversations before retrieving."""
    question = state["question"]

    # Search conversation history for related past Q&A
    past_context = conversation_memory.recall(question)

    if past_context:
        print(f"\n🧠 Using memory from past {conversation_memory.count()} conversation(s)")
    else:
        print(f"\n🧠 No relevant memory found (total saved: {conversation_memory.count()})")

    return {**state, "memory_context": past_context}


def retrieve(state: AgentState) -> AgentState:
    """Retrieve study documents from FAISS."""
    query = state.get("rewritten_question") or state["question"]
    results = study_memory.search(query, k=3)

    docs = [r["content"] for r in results]
    subject = results[0]["subject"] if results else "General"
    attempts = state.get("attempts", 0) + 1

    return {
        **state,
        "documents": docs,
        "subject": subject,
        "attempts": attempts
    }


def grade_relevance(state: AgentState) -> AgentState:
    """Grade if retrieved documents match the question topic."""
    question = state["question"]
    docs = state.get("documents", [])

    question_words = set(question.lower().split())
    relevant = False

    for doc in docs:
        doc_words = set(doc.lower().split())
        overlap = question_words & doc_words
        if len(overlap) >= 2:
            relevant = True
            break

    score = "relevant" if relevant else "irrelevant"
    return {**state, "relevance_score": score}


def rewrite_query(state: AgentState) -> AgentState:
    """Rewrite question for better academic search."""
    original = state["question"]
    prompt = f"""Rewrite this student question to be more specific for an academic search.
Original: {original}
Academic query:"""

    result = pipe(prompt, max_new_tokens=40)
    full = result[0]["generated_text"]
    rewritten = full.replace(prompt, "").strip().split("\n")[0]

    print(f"\n🔄 Query Rewritten: {rewritten}")
    return {**state, "rewritten_question": rewritten}


def generate(state: AgentState) -> AgentState:
    """Generate study answer using docs + memory context."""
    question = state["question"]
    docs = state.get("documents", [])
    memory_context = state.get("memory_context", "")
    subject = state.get("subject", "General")

    # Handle greetings
    if not state.get("retrieval_needed", True):
        responses = {
            "hi": "Hello! I'm your study assistant. What subject are you studying?",
            "hello": "Hi! Ready to help you study. What topic do you need help with?",
            "hey": "Hey! Ask me anything about Maths, Physics, Chemistry, Biology, History or CS!",
            "thanks": "You're welcome! Keep studying hard! 📚",
            "thank you": "Happy to help! All the best for your exams!",
            "bye": "Goodbye! Good luck with your studies! 🎓"
        }
        answer = responses.get(
            question.lower().strip(),
            "Hello! What would you like to study today?"
        )
        return {**state, "generation": answer}

    # Build context — combine FAISS docs + past memory
    study_context = "\n\n".join(docs[:2]) if docs else "No study material found."

    # Add memory context if available
    memory_section = ""
    if memory_context:
        memory_section = f"\n\nFrom our previous conversation:\n{memory_context}"

    prompt = f"""You are a helpful study assistant and exam coach.
Explain clearly using the study material provided.
Use simple language suitable for students.

Study Material:
{study_context}
{memory_section}

Student Question: {question}

Clear Explanation:"""

    result = pipe(prompt, max_new_tokens=150)
    full_output = result[0]["generated_text"]
    answer = full_output.replace(prompt, "").strip().split("\n")[0]

    # Add subject tag
    final_answer = f"[{subject}] {answer}"

    # NEW: Save this Q&A to conversation memory
    conversation_memory.save(question, answer, subject)

    return {**state, "generation": final_answer}


def save_memory(state: AgentState) -> AgentState:
    """NEW: Confirm memory was saved after generation."""
    total = conversation_memory.count()
    print(f"\n📚 Memory bank: {total} conversation(s) stored")
    return state
