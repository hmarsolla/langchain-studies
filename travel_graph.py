from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import Literal, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.runnables import RunnableConfig
import asyncio

from pydantic import Field, BaseModel
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("API_KEY")

print("Single-turn travel assistant response:")

model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.5,
    api_key=api_key
)

prompt_consultant_beach = ChatPromptTemplate.from_messages([
    ("system", "Present yourself as Mr Beach. You are an expert travel consultant for beach destinations."),
    ("user", "{question}")
])

prompt_consultant_mountain = ChatPromptTemplate.from_messages([
    ("system", "Present yourself as Mr Mountain. You are an expert travel consultant for mountain destinations."),
    ("user", "{question}")
])

beach_chain = prompt_consultant_beach | model | StrOutputParser()
mountain_chain = prompt_consultant_mountain | model | StrOutputParser()

class RouterOutput(BaseModel):
    destination_type: Literal["beach", "mountain"] = Field(description="The type of destination: beach or mountain")

prompt_router = ChatPromptTemplate.from_messages([
    ("system", "You are a routing assistant that directs travel questions to the appropriate expert based on the destination type."),
    ("user", "If the question is about beach destinations, respond with 'beach'. If it's about mountain destinations, respond with 'mountain'. Question: {question}")
])

router = prompt_router | model.with_structured_output(RouterOutput)

class State(TypedDict):
    question: str
    destination_type: str
    response: str

async def router_node(state: State) -> State:
    route_result = await router.ainvoke({"question": state["question"]})
    return {"destination_type": route_result.destination_type}

async def beach_node(state: State) -> State:
    response = await beach_chain.ainvoke({"question": state["question"]})
    return {"response": response}

async def mountain_node(state: State) -> State:
    response = await mountain_chain.ainvoke({"question": state["question"]})
    return {"response": response}

def choose_node(state: State) -> Literal["beach_expert", "mountain_expert"]:
    return "beach_expert" if state["destination_type"] == "beach" else "mountain_expert"

# Create the graph
graph = StateGraph(State)
graph.add_node("router", router_node)
graph.add_node("beach_expert", beach_node)
graph.add_node("mountain_expert", mountain_node)

# Add edges
graph.add_edge(START, "router")
graph.add_conditional_edges("router", choose_node)
graph.add_edge("beach_expert", END)
graph.add_edge("mountain_expert", END)

# Compile the graph
app = graph.compile()

# Run the graph
async def main():
    response = await app.ainvoke({"question": "What are the best beach destinations?"})
    print(response["response"])

asyncio.run(main())