docs = retriever.invoke(question)
score = evaluate_retrieval(
    question,
    docs
)