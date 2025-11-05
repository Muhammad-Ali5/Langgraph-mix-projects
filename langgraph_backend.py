from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, AIMessage
from langchain_groq import ChatGroq  # Changed import
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import os

load_dotenv()

# Initialize the LLM with streaming enabled
llm = ChatGroq(
    model="llama-3.1-8b-instant",  # Fast, available model on Groq
    temperature=0.7,
)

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

# Set up memory checkpoint
checkpointer = MemorySaver()

# Define the graph
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

# Compile the graph with checkpointer
chatbot = graph.compile(checkpointer=checkpointer)