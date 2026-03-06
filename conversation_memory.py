# This is the NEW file that handles memory across conversations

class ConversationMemory:
    def __init__(self):
        # Stores all past questions and answers
        self.history = []

    def save(self, question: str, answer: str, subject: str):
        """Save a Q&A pair to memory."""
        self.history.append({
            "question": question,
            "answer": answer,
            "subject": subject
        })
        print(f"\n💾 Saved to memory: [{subject}] {question[:40]}...")

    def recall(self, current_question: str) -> str:
        """Find past conversations relevant to current question."""
        if not self.history:
            return ""

        current_words = set(current_question.lower().split())
        relevant = []

        for item in self.history:
            past_words = set(item["question"].lower().split())
            overlap = current_words & past_words

            # If 2+ words match, this past Q&A is relevant
            if len(overlap) >= 2:
                relevant.append(
                    f"Q: {item['question']}\nA: {item['answer']}"
                )

        if relevant:
            print(f"\n🧠 Memory recalled: {len(relevant)} past conversation(s)")
            return "\n\n".join(relevant[-2:])  # Return last 2 relevant

        return ""

    def get_all(self) -> list:
        return self.history

    def count(self) -> int:
        return len(self.history)