from langchain_core.messages import SystemMessage, HumanMessage

if __name__ == "__main__":
    #question = "What is a mortgage?"

    #prompt = f"""
    #You are a professional banking assistant.
    #Answer questions in simple English.

    #Customer question: {question}
    #"""

    #print (prompt)


    #messages = [
    #    SystemMessage(
    #        content="You are a professional banking assistant."
    #    ),
    #    HumanMessage(
    #        content="What is a mortgage?"
    #    )
    #]

    #print (messages[0].type, ":", messages[0].content)
    #print (messages[1].type, ":", messages[1].content)
        
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a professional banking assistant."),
        ("human", "{question}")
    ])

    result = prompt.invoke({
        "question": "What is a mortgage?",
    })

    print(result.to_messages())