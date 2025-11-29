from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()
chat_model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)

class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description="Give the sentiment of the feedback")

pydantic_parser = PydanticOutputParser(pydantic_object=Feedback)


prompt_1 = PromptTemplate(
    template="Classify the sentiment of the feedback whether positive or negative \n {feedback} {format_instructions}",
    input_variables=['feedback'],
    partial_variables={'format_instructions': pydantic_parser.get_format_instructions()}
)

sentiment_chain = prompt_1 | chat_model | pydantic_parser # | RunnableLambda(lambda x: {"sentiment": x.sentiment})

prompt_2 = PromptTemplate(
    template="Based on the positive sentiment, give the appropriate feedback to the customer \n {feedback}",
    input_variables=['feedback']
)

prompt_3 = PromptTemplate(
    template="Based on the negative sentiment, give the appropriate feedback to the customer \n {feedback}",
    input_variables=['feedback']
)

branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt_2 | chat_model | StrOutputParser()),
    (lambda x: x.sentiment == "negative", prompt_3 | chat_model | StrOutputParser()),
    RunnableLambda(lambda x: "Could not find the sentiment")
)

chain = sentiment_chain | branch_chain
response = chain.invoke({"feedback": "this is a terrible phone"})
print(response)



