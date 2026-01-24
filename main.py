from unittest import result
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch
from typing import List
from pydantic import BaseModel, Field

# import os
load_dotenv()
# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches over internet
#     Args:
#         query: The query to search for
#     Returns:
#         The search result
#     """
#     print(f"Searching for {query}")
#     # return("Tokyo weather is sunny") 
#     return tavily.search(query=query) # with real searching capability
class Source(BaseModel):
    """Schema for a source used by the agent"""

    url:str = Field(description="The url of the source")

class AgentResponse(BaseModel):
    """Schema for the agent response with answer and sources"""

    answer:str = Field(description="The agent's response to the query")
    sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

# create an agent
llm = ChatOpenAI(model="gpt-5")
# tools = [search] # giving the agent a tool, with a search capability
tools = [TavilySearch()] # giving the agent a tool, with a search capability
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)
# end of creating an agent

def main():
    print("Hello from langchain-course!")
    result = agent.invoke({"messages": [HumanMessage("Tell me in 3 sentences who is the israeli entrepreneur Koren Tako.")]})
    # result = agent.invoke({"messages": [HumanMessage("What is the weather in Tokyo?")]})
    # result = agent.invoke({"messages": [HumanMessage("search for 3 job postings for an AI Engineer using langchain in the area of Tel-Aviv on Linkedin and list their details")]})
    print(result)

if __name__ == "__main__":
    main()
