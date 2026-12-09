# Changed by Koorosh
import datetime

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from schemas import AnswerQuestion, ReviseAnswer

llm = ChatOpenAI(model="gpt-6.2-sol")
parser = JsonOutputToolsParser(return_id=True)
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])

actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert researcher.
Current time: {time}

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. Recommend search queries to research information and improve your answer.""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(
    time=lambda: datetime.datetime.now().isoformat(),
)


first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)

# This statement creates a LangChain chain that instructs the LLM to generate 
# a structured response conforming to your AnswerQuestion Pydantic schema.
#=========================================================
# Your statement is equivalent to writing
# Step 1: Configure the LLM

            #----------------------------------------------------------
            # what does tools=[AnswerQuestion] mean?
            #This allows LangChain to inspect the class definition and extract its schema.
            #
            #Internally, the conversion mechanism recognizes that AnswerQuestion 
            # inherits from Pydantic's BaseModel.
            #
            #Conceptually, LangChain performs something similar to:
            #if isinstance(tool, type) and issubclass(tool, BaseModel):
            #
            #    schema = tool.model_json_schema()
            #
            #    # Convert schema into a tool definition
            # LangChain converts your class into a JSON-compatible tool definition 
            # containing its name, description, fields, data types and required parameters.
            #----------------------------------------------------------

#llm_with_tools = llm.bind_tools(
#    tools=[AnswerQuestion],
#    tool_choice="AnswerQuestion"
#)
#
# Step 2: Retrieve the prompt template
#prompt = first_responder_prompt_template
#
# Step 3: Connect the prompt and the LLM
#first_responder = prompt | llm_with_tools
#=========================================================

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], #Tells the LLM which tool is available
    tool_choice="AnswerQuestion" #Requires the LLM to generate a call to this particular tool
    #Without forcing the tool choice, depending on the model's configuration, 
    # the LLM might respond with ordinary text.
)

revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
            - [1] https://example.com
            - [2] https://example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""

revisor = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")


if __name__ == "__main__":
    human_message = HumanMessage(
        content="Write about AI-Powered SOC / autonomous soc  problem domain,"
        " list startups that do that and raised capital."
    )
    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
        | parser_pydantic
    )

    res = chain.invoke(input={"messages": [human_message]})
    print(res)
