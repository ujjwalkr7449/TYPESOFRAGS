class RAGSystem:

    def rewrite_query(self, question):
        pass

    def retrieve(self, query):
        pass

    def rerank(self, documents):
        pass

    def generate(self, question, documents):
        pass
    def run(self, question):

        query = self.rewrite_query(question)

        docs = self.retrieve(query)

        docs = self.rerank(docs)

        return self.generate(question, docs)