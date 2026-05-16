from retrieve import retrieve

def generate_answer(question, context_chunks):
    context = "\n".join(context_chunks)

    answer = f"""
Question: {question}

Relevant information found:
{context}

Answer:
Based on the retrieved information, {context}
"""
    return answer

def main():
    print("Mini RAG Assistant")
    print("Ask a question about RAG, embeddings, FAISS, chunking, retrieval, or generation.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Your question: ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        context_chunks = retrieve(question)
        answer = generate_answer(question, context_chunks)

        print("\n" + answer)
        print("-" * 50)

if __name__ == "__main__":
    main()
