from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
# from langchain.globals import set_debug
from pydantic import Field, BaseModel
from dotenv import load_dotenv

import os

load_dotenv()
api_key = os.getenv("API_KEY")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.7
)

questions = [
    "Suggest a city based on my interest in playing Magic The Gathering and RPG.",
    "Suggest places to visit in this city."
]

template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful travel assistant."),
    ("placeholder", "{history}"),
    ("user", "{input}")
])

chain = template | llm | StrOutputParser()

memory = {}
session_id = "travel_session"

def session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in memory:
        memory[session_id] = InMemoryChatMessageHistory()
    return memory[session_id]


memory_chain = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=session_history,
    input_messages_key="input",
    history_messages_key="history"
)

for question in questions:
    response = memory_chain.invoke({
        "input": question
        },
        config={"session_id": session_id}
    )
    print(f"Me: {question}")
    print(f"AI: {response}\n")