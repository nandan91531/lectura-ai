from src.rag.generation import ask_question


def main() -> None:
    print("Lectura AI — terminal chat. Type 'exit' to stop.")
    while True:
        question = input("\nAsk your question: ").strip()
        if question.lower() == "exit":
            print("Chatbot closed.")
            break
        if not question:
            print("Please enter a question.")
            continue

        print("Searching relevant lecture content...")
        answer, sources = ask_question(question)

        print("\n" + "=" * 60 + "\nANSWER\n" + "=" * 60)
        print(answer)
        for s in sources:
            print(f"\n[{s['start_fmt']} -> {s['end_fmt']}]")
        print("=" * 60)


if __name__ == "__main__":
    main()
