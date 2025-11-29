from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()
chat_model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

text = """Vector search has revolutionized information retrieval by enabling semantic similarity matching rather than traditional keyword-based search. This paper comprehensively analyzes the evolution of vector search technologies, from early sparse vector models like TF-IDF to dense neural embeddings using transformers. We present benchmarking results showing modern approximate nearest neighbor (ANN) algorithms achieving 95%+ recall while reducing search latency from 200ms to 2ms compared to exact search. The study also introduces a novel hybrid indexing approach that combines inverted indices with HNSW graphs, demonstrating 40% improvement in retrieval accuracy for long-tail queries. The exponential growth of unstructured data—text, images, audio, and video—has created unprecedented challenges for information retrieval systems. Traditional keyword-based search methods, while effective for exact匹配, struggle with semantic understanding, synonymy, and multimodal content. Vector search addresses these limitations by representing data as mathematical embeddings in high-dimensional space, where similarity is measured using distance metrics like cosine similarity or Euclidean distance.
"""

template_1 = PromptTemplate(
    template="Write a short note on the given following text: \n {text}",
    input_variables=['text']
)

template_2 = PromptTemplate(
    template="Form the 5 questions and answers from the following text: \n {text}",
    input_variables=['text']
)

template_3 = PromptTemplate(
    template="make a single document and display it for the following: \n {notes} {quiz}",
    input_variables=['notes', 'quiz']
)

parallel_chain = RunnableParallel({
    'notes': template_1 | chat_model | StrOutputParser(),
    'quiz': template_2 | chat_model | StrOutputParser()
})

merge_chain = template_3 | chat_model | StrOutputParser()

chain = parallel_chain | merge_chain
response = chain.invoke({'text': text})

print(response)