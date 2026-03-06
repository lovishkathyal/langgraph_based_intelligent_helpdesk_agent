from graph_builder import build_graph
from utils import print_banner, print_separator

def main():
    print_banner()
    app = build_graph()

    print("\n💬 Ask your study question. Type 'exit' to quit.\n")

    while True:
        user_input = input("Student: ").strip()

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print("\nGoodbye! Good luck with your exams! 🎓\n")
            break

        print("\n🔍 Agent thinking...\n")

        result = app.invoke({
            "question": user_input,
            "rewritten_question": "",
            "documents": [],
            "generation": "",
            "retrieval_needed": True,
            "relevance_score": "",
            "attempts": 0,
            "chat_history": [],
            "memory_context": "",
            "subject": ""
        })

        print(f"\n🤖 Tutor: {result['generation']}")
        print_separator()


if __name__ == "__main__":
    main()

