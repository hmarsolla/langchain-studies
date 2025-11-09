from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain.globals import set_debug
from pydantic import Field, BaseModel
from dotenv import load_dotenv

import os

load_dotenv()
api_key = os.getenv("API_KEY")

set_debug(True)

days = 7
number_of_children = 2
interests = "playing Magic The Gathering and RPG"
city = "São Paulo"

itinerary_prompt_template = PromptTemplate(
    input_variables=["days", "number_of_children", "interests", "city"],
    template="""
    Create a {days}-day travel itinerary for a family with {number_of_children} children who enjoy {interests}, in the city of {city}.
    """
)

class Destination(BaseModel):
    city: str = Field(..., description="The city to be visited")
    reason: str = Field(..., description="The main reason to visit the city")

class Restaurant(BaseModel):
    city: str = Field(..., description="The city to be visited")
    restaurants: str = Field(..., description="A list of recommended restaurants in the city")

destination_parser = JsonOutputParser(pydantic_object=Destination)
restaurant_parser = JsonOutputParser(pydantic_object=Restaurant)

city_suggestion_template = PromptTemplate(
    input_variables=["interests"],
    partial_variables={"output_parser": destination_parser.get_format_instructions()},
    template="""
    Suggest a city based on my interest in {interests}. 
    {output_parser}
    """
)

restaurant_template = PromptTemplate(
    partial_variables={"output_parser": restaurant_parser.get_format_instructions()},
    template="""
    Suggest a list of restaurants in {city}.
    {output_parser}
    """
)

cultural_template = PromptTemplate(
    template="""
    Suggest a list of cultural activities to do in {city}.
    """
)

# Initialize Gemini through LangChain
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=api_key,
    temperature=0.7
)

# chain1 = template | llm | StrOutputParser()

# response = chain1.invoke({
#     "days": days,
#     "number_of_children": number_of_children,
#     "interests": interests,
#     "city": city
# })

# chain2 = city_suggestion_template | llm | destination_parser

# response = chain2.invoke({
#     "interests": interests
# })

chain1 = city_suggestion_template | llm | destination_parser
chain2 = restaurant_template | llm | restaurant_parser
chain3 = cultural_template | llm | StrOutputParser()

chain = (chain1 | chain2 | chain3)

response = chain.invoke({
    "interests": interests,
})

print(response)