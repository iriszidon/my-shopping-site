# from langchain import hub
from pyexpat import model
from unittest import result
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent # a runnable object. A lang-chain chain
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
import os
load_dotenv()

# The tools that we gice to our agent. Tools are objects that allow the llm integrate to external APIs
tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4")
my_name = os.environ.get("USERNAME")
react_prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt) # this will create a resoning chain
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True) # the 'agent' is acually a chain
chain = agent_executor

def main():
    print(f"Hello {my_name}, invoke the chain!")
    result = chain.invoke(
    input={
        "input":"search for 3 job postings for an ai engineer using langchain in Tel-Aviv on linkedin and list their details",
    })
    print(result)

if __name__ == "__main__":
    main()
