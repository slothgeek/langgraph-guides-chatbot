from dotenv import load_dotenv
import os

# Cargar variables de entorno
load_dotenv()

# Verificar que las variables están cargadas
print("LANGCHAIN_API_KEY:", "✓ Configurada" if os.getenv("LANGCHAIN_API_KEY") else "✗ No encontrada")
print("OPENAI_API_KEY:", "✓ Configurada" if os.getenv("OPENAI_API_KEY") else "✗ No encontrada")

# Prueba simple de LangGraph
from langgraph.graph import StateGraph
from typing import TypedDict

class State(TypedDict):
    mensaje: str

def nodo_saludo(state: State):
    return {"mensaje": "¡Hola desde LangGraph!"}

# Crear grafo
workflow = StateGraph(State)
workflow.add_node("saludo", nodo_saludo)
workflow.set_entry_point("saludo")
workflow.set_finish_point("saludo")

app = workflow.compile()

# Ejecutar
resultado = app.invoke({"mensaje": ""})
print("\nResultado:", resultado)