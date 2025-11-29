from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()
chat_model = ChatOpenAI()

parser = StrOutputParser()

template_1 = PromptTemplate(
    template='Give me description of cell_phone {phone}',
    input_variables=['phone']
)

template_2 = PromptTemplate(
    template="I want the advantages from the following text: \n {text}",
    input_variables=['text']
)

chain = template_1 | chat_model | parser | template_2 | chat_model | parser
response = chain.invoke({"phone": "IPhone 16 pro"})
print(response)

# chain.get_graph().print_ascii()
