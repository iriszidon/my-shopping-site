# from langchain import hub
import os

from dotenv import load_dotenv
from langchain_classic import hub
from langchain_classic.agents import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent  # a runnable object. A lang-chain chain

# from langchain_core.output_parsers import PydanticOutputParser
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schemas import AgentResponse

load_dotenv()

# The tools that we gice to our agent. Tools are objects that allow the llm integrate to external APIs
tools = [TavilySearch()]
llm = ChatOpenAI(model="gpt-4")
my_name = os.environ.get("USERNAME")

react_prompt = hub.pull("hwchase17/react")
# output_parser = PydanticOutputParser(pydantic_object=AgentResponse)
structured_llm = llm.with_structured_output(AgentResponse)  # make the output return formatted according to a schema
react_prompt_with_format_instructions = PromptTemplate(
    template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
    input_variables=["input", "agent_scratchpad", "tool_names"],
    # ).partial(format_instructions=output_parser.get_format_instructions())
).partial(format_instructions="")


agent = create_react_agent(
    llm=llm, tools=tools, prompt=react_prompt_with_format_instructions
)  # this will create a resoning chain
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)  # the 'agent' is acually a chain
extract_output = RunnableLambda(lambda x: x["output"])
# parse_output = RunnableLambda(lambda x: output_parser.parse(x))
# chain = agent_executor |  extract_output | parse_output
chain = agent_executor | extract_output | structured_llm


def main():
    print(f"Hello {my_name}, invoke the chain!")
    result = chain.invoke(
        input={
            "input": "search for 3 job postings for an ai engineer using langchain in Tel-Aviv on linkedin and list their details",
        }
    )
    print(result)


if __name__ == "__main__":
    main()
