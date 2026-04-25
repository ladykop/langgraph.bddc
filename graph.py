from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.tools import create_retriever_tool

from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


load_dotenv(override=True)


chunks = [
    "My name is Fatimaezzahra Ballout, I am a student.",
    "I am 22 years old.",
    "I live in Casablanca."
]


embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vector_store = Chroma.from_texts(
    texts=chunks,
    collection_name="cv_collection",  
    embedding=embedding_model
)

retriever = vector_store.as_retriever()

retriever_tool = create_retriever_tool(
    retriever=retriever,
    name="cv_tool",
    description="Useful for answering questions about me (name, age, location)."
)

@tool
def get_employee_info(name: str):
    """Get employee information including name, salary and seniority."""
    return {
        "name": name,
        "salary": 1200,
        "seniority": 5
    }

@tool
def send_email(email: str, subject: str, content: str):
    """Send an email to a given address."""
    print(f"\nSending email to {email}")
    print(f"Subject: {subject}")
    print(f"Content: {content}\n")
    return f"Email sent to {email}"


llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0
)


agent = create_agent(
    model=llm,
    tools=[retriever_tool, get_employee_info, send_email],
    system_prompt="You are a helpful assistant that MUST use tools when relevant."
)

if __name__ == "__main__":
    response = agent.invoke(
        {
            "messages": [
                HumanMessage(content="Where do I live?")
            ]
        }
    )

    print("\nAnswer:")
    print(response["messages"][-1].content)