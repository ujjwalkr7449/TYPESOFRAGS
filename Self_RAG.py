answer = llm.generate(question, context)

evaluation = llm.evaluate(
    question=question,
    context=context,
    answer=answer
)
