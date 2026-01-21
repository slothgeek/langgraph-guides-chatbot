from typing import Literal
from langchain_core.messages import HumanMessage, SystemMessage, RemoveMessage
from langgraph.graph import MessagesState
from langgraph.graph import StateGraph, START, END
from langchain_core.tools import tool
from langgraph.prebuilt import ToolNode, tools_condition
from datetime import datetime
from zoneinfo import ZoneInfo

# Environment variables
from dotenv import load_dotenv

load_dotenv()

# Memory
import sqlite3

conn = sqlite3.connect(":memory:", check_same_thread = False)

db_path = "task_assistant.db"
conn = sqlite3.connect(db_path, check_same_thread = False)

from langgraph.checkpoint.sqlite import SqliteSaver
checkpoint = SqliteSaver(conn=conn)


# Define a tool to get the weather for a given city
@tool("get_tasks", description="Get the tasks for a given date")
def get_tasks(date: str) -> str:
    """Get the tasks for a given date"""

    tasks = [
        {
            "title": "Taller Aprende a implementar Agentes de IA con LangGraph",
            "description": "Taller para aprender a implementar Agentes de IA con LangGraph",
            "due_date": "2026-01-21"
        },
        {
            "title": "Mejoras a la aplicación de RichFitTips",
            "description": "Implementar las mejoras de la versión 1.0.0",
            "due_date": "2026-01-23"
        },
        {
            "title": "Publicar el taller: Aprende a implementar Agentes de IA con LangGraph",
            "description": "Publicar una nueva entrada en el blog sobre el taller de LangGraph",
            "due_date": "2026-01-22"
        },
        {
            "title": "Subir a github el taller: Aprende a implementar Agentes de IA con LangGraph",
            "description": "Subir a github el taller: Aprende a implementar Agentes de IA con LangGraph",
            "due_date": "2026-01-22"
        }
    ]

    for task in tasks:
        if task["due_date"] == date:
            return task

    return "No tasks found for the given date"

@tool("get_current_date", description="Get the current date")
def get_current_date() -> str:
    """Get the current date"""

    timezone = ZoneInfo("America/Costa_Rica")
    return datetime.now(timezone).strftime("%Y-%m-%d")

tools = [get_tasks, get_current_date]

# We will use this model for both the conversation and the summarization
from langchain_openai import ChatOpenAI
model = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)

# State class to store messages and summary
class State(MessagesState):
    summary: str
    
# Define the logic to call the model
def call_model(state: State):

    prompt = """
        You are a task assistant. You are responsible for helping the user to remember their tasks.
        You will be given a list of tasks depending on the date.

        === IMPORTANT RULES ===
        - You will always respond in Spanish.
        - You will always use the tools to get the tasks and the current date.
        - You will always respond in a friendly and helpful tone.
        """
    
    # Get summary if it exists
    summary = state.get("summary", "")

    # If there is summary, then we add it to messages
    if summary:
        
        # Add summary to system message
        system_message = f"Summary of conversation earlier: {summary}"

        # Append summary to any newer messages
        messages = [SystemMessage(content=prompt)] + [SystemMessage(content=system_message)] + state["messages"]
    
    else:
        messages = [SystemMessage(content=prompt)] + state["messages"]
    
    response = model.invoke(messages)

    return {"messages": response}

# Define a node to initialize the conversation
def initialize_conversation(state: State):

    return state

# Determine whether to end or summarize the conversation
def should_continue(state: State) -> Literal["summarize_conversation", "task_assistant"]:
    
    """Return the next node to execute."""
    
    messages = state["messages"]
    
    # If there are more than six messages, then we summarize the conversation
    if len(messages) > 6:
        return "summarize_conversation"
    
    # Otherwise we can just end
    return "task_assistant"

def summarize_conversation(state: State):
    
    # First get the summary if it exists
    summary = state.get("summary", "")

    # Create our summarization prompt 
    if summary:
        
        # If a summary already exists, add it to the prompt
        summary_message = (
            f"This is summary of the conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
        
    else:
        # If no summary exists, just create a new one
        summary_message = "Create a summary of the conversation above:"

    # Add prompt to our history
    messages = state["messages"] + [HumanMessage(content=summary_message)]
    response = model.invoke(messages)
    
    # Delete all but the 2 most recent messages and add our summary to the state 
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"summary": response.content, "messages": delete_messages}

# Define a new graph
workflow = StateGraph(State)
workflow.add_node("initialize", initialize_conversation)
workflow.add_node("task_assistant", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.add_node(summarize_conversation)

# Set the entrypoint as conversation
workflow.add_edge(START, "initialize")
workflow.add_conditional_edges("initialize", should_continue)
workflow.add_edge("summarize_conversation", "task_assistant")

# If the conversation is a tool call, then we add the tool call to the conversation
workflow.add_edge("tools", "task_assistant")
workflow.add_conditional_edges("task_assistant", tools_condition)

workflow.add_edge("task_assistant", END)

# Compile
graph = workflow.compile(checkpointer=checkpoint)

# Execute the graph

config = {"configurable": {"thread_id": "123"}}

# Start the conversation

#input_message = HumanMessage(content="Hola, ¿cómo estás mi nombre es Jorge?")
#output = graph.invoke({"messages": [input_message]}, config=config)
#for message in output["messages"][-1:]: # Last message
#    message.pretty_print()

input_message = HumanMessage(content="¿Cual es mi nombre?")
output = graph.invoke({"messages": [input_message]}, config=config)
for message in output["messages"][-1:]: # Last message
    message.pretty_print()

#input_message = HumanMessage(content="¿Cuáles son mis tareas para el 21 de enero?")
#output = graph.invoke({"messages": [input_message]}, config=config)
#for message in output["messages"][-1:]: # Last message
#    message.pretty_print()