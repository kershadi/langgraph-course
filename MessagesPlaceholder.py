from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a banking assistant."),
    MessagesPlaceholder(variable_name="messages")
])

from langchain_core.messages import HumanMessage

#result = prompt.invoke({
#    "messages": [
#        HumanMessage(content="What is a mortgage?")
#    ]
#})

from langchain.messages import AIMessage

""" result = prompt.invoke({
    "messages": [
        HumanMessage(
            content="What is a mortgage?"
        ),
        AIMessage(
            content="A mortgage is a loan used to purchase a property."
        ),
        HumanMessage(
            content="What are its advantages?"
        )
    ]
}) """

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

result = prompt.invoke({
    "domain": "banking",

    "history": [
        HumanMessage(content="What is a mortgage?"),
        AIMessage(content="A mortgage is a property loan.")
    ],

    "question": "What are its advantages?"
})

print(result)