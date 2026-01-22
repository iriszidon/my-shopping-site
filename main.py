from unittest import result
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch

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

# create an agent
llm = ChatOpenAI(model="gpt-5")
# tools = [search] # giving the agent a tool, with a search capability
tools = [TavilySearch()] # giving the agent a tool, with a search capability
agent = create_agent(model=llm, tools=tools)
# end of creating an agent

def main():
    print("Hello from langchain-course!")
    # result = agent.invoke({"messages": [HumanMessage("What is the weather in Tokyo?")]})
    result = agent.invoke({"messages": [HumanMessage("search for 3 job postings for an AI Engineer using langchain in the area of Tel-Aviv on Linkedin and list their details")]})
    print(result)

if __name__ == "__main__":
    main()
