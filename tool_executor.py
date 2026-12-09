from dotenv import load_dotenv

load_dotenv()

#StructuredTool is a class in LangChain that allows you to convert 
# an ordinary Python function into a tool with a defined input schema 
# that an LLM can understand and request to execute.
#when building an AI agent, we need a standardized mechanism to describe:
#- The function's name and purpose.
#- The parameters it accepts.
#- The expected data type of each parameter.
#- How to validate the inputs.
#- How to execute the function.
#StructuredTool provides this standardized mechanism.
#The most important thing to understand is that @tool and 
# StructuredTool.from_function() are two different ways of creating essentially 
# the same type of tool.
#
#The @tool decorator actually creates a StructuredTool object behind the scenes by default.
from langchain_core.tools import StructuredTool


from langchain_tavily import TavilySearch


#ToolNode is a prebuilt class in LangGraph responsible for executing tools 
# requested by an LLM and returning their results to the graph's state.
#
#Remember that when an LLM generates a tool call, it does not actually execute 
# the corresponding Python function. We need a component to execute that 
# function on behalf of the LLM.

#That is the responsibility of ToolNode.
from langgraph.prebuilt import ToolNode

from schemas import AnswerQuestion, ReviseAnswer

tavily_tool = TavilySearch(max_results=5)


def run_queries(search_queries: list[str], **kwargs):
    """Run the generated queries."""
    return tavily_tool.batch([{"query": query} for query in search_queries])


execute_tools = ToolNode(
    [
        StructuredTool.from_function(run_queries, name=AnswerQuestion.__name__),
        StructuredTool.from_function(run_queries, name=ReviseAnswer.__name__),
    ]
)
