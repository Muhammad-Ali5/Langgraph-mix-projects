from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq  # Changed import
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import sqlite3
import os

load_dotenv()

# =========================LLM Setup======================
# Initialize the LLM with streaming enabled
llm = ChatGroq(
    model="llama-3.1-8b-instant",  # Fast, available model on Groq
    temperature=0.7,
)
# ==========================Graph Node Definition======================
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState) -> dict:
    messages = state["messages"]
    try:
        # Stream the response from the LLM
        full_response = ""
        for chunk in llm.stream(messages):
            full_response += chunk.content
            yield {"messages": [AIMessage(content=chunk.content)]}
    except Exception as e:
        print(f"Error in chat_node: {str(e)}")
        yield {"messages": [SystemMessage(content="Sorry, I hit an error. Please try again.")]}
    # Ensure the final accumulated response is saved
    yield {"messages": [AIMessage(content=full_response)]}

# ==========================Database Setup======================
conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)
# Set up memory checkpoint
checkpointer = SqliteSaver(conn=conn)
# ==========================Graph Definition======================
# Define the graph
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# Compile the graph with checkpointer
chatbot = graph.compile(checkpointer=checkpointer)

# ==========================Database Operations======================
# Function to load all messages from a thread
def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)

# ==========================testing====================
# CONFIG = {"configurable": {"thread_id": {"thread_id": "thread-1"}}}
# response = chatbot.invoke(
#     {"messages": [HumanMessage(content="what is my name, and capital of pakistan")]},
#     config=CONFIG,
# )
# print(response)
