docs = retriever.invoke(question)
score = evaluate_retrieval(
    question,
    docs
)
if score < 0.5:
    docs = web_search(question)
answer = generate_answer(question, docs)