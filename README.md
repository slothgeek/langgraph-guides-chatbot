# Tutorial: Chatbot con LangGraph

Este tutorial te guiará a través de la construcción de un chatbot inteligente usando LangGraph, un framework especializado para construir agentes de IA con control total sobre la lógica y el flujo de ejecución.

## 1. ¿Qué es LangGraph, explicado fácil?

**LangGraph** es un framework para crear flujos de trabajo con inteligencia artificial, donde una IA puede tomar decisiones, repetir pasos, cambiar de camino o pedir ayuda a otras IAs.

Si LangChain te permite conectar herramientas, LangGraph te permite organizar el razonamiento.

👉 Pensalo como un mapa de decisiones para una IA.

### Características principales:

- **Ejecución Duradera**: Los agentes pueden ejecutarse por largos períodos manteniendo su estado
- **Human-in-the-loop**: Permite incorporar intervención humana en la toma de decisiones
- **Memoria**: Sistema de estado compartido entre nodos para razonamiento continuo
- **Debugging**: Integración con LangSmith para visibilidad completa del flujo

LangGraph es utilizado por compañías como Replit, Klarna y Elastic, lo que demuestra su robustez y escalabilidad en producción.

## 2. Conceptos Fundamentales

Para una explicación detallada de los conceptos de LangGraph, te recomendamos leer el artículo completo: [Construyendo Agentes de IA con LangChain y LangGraph: Conceptos](https://jorgecastrillo.blog/construyendo-agentes-de-ia-con-langchain-y-langgraph-conceptos/)

### Conceptos clave que debes conocer:

- **Estado (State)**: Memoria compartida entre todos los nodos del agente
- **Nodo (Node)**: Función individual que realiza una tarea específica
- **Arista (Edge)**: Conexión entre nodos que define el flujo de ejecución
- **Grafo (Graph)**: Estructura completa del agente con todos sus nodos y aristas
- **Arista Condicional**: Conexión que evalúa condiciones para determinar el siguiente nodo

## 3. Objetivos

Este tutorial tiene como objetivo:

1. **Aprender los fundamentos de LangGraph** mediante un ejemplo práctico
2. **Construir un asistente de tareas** que pueda consultar información y mantener contexto
3. **Implementar gestión de memoria** mediante resumen de conversaciones largas
4. **Integrar herramientas (tools)** que permitan al agente interactuar con datos externos
5. **Comprender el flujo condicional** entre nodos basado en el estado del agente

## 4. Antes de empezar
### 4.1 Instalación de paquetes
```bash
pip install langgraph-cli langgraph-api langgraph-checkpoint-sqlite
```

### 4.2 Archivos adicionales
```
-- langraph.json # Archivo necesario para correr el grafo en langsmith
```

### 4.3 Ejecuta el entorno de desarrollo
```bash
langgraph dev
```

## 5. Conceptos Cubiertos

### 5.1. Definición del Estado (State)

El estado es la memoria compartida que permite a los nodos comunicarse entre sí. En este ejemplo, extendemos `MessagesState` para incluir un campo de resumen:

```python
from langgraph.graph import MessagesState

class State(MessagesState):
    summary: str
```

**Explicación**: `MessagesState` proporciona automáticamente un canal `messages` para el historial de conversación. Agregamos `summary` para almacenar resúmenes de conversaciones anteriores cuando el historial se vuelve muy largo.

### 5.2. Creación de Herramientas (Tools)

Las herramientas permiten al agente interactuar con el mundo exterior. Definimos dos herramientas:

```python
from langchain_core.tools import tool

@tool("get_tasks", description="Get the tasks for a given date")
def get_tasks(date: str) -> str:
    """Get the tasks for a given date"""
    # ... lógica para obtener tareas
    return task

@tool("get_current_date", description="Get the current date")
def get_current_date() -> str:
    """Get the current date"""
    timezone = ZoneInfo("America/Costa_Rica")
    return datetime.now(timezone).strftime("%Y-%m-%d")
```

**Explicación**: Las herramientas son funciones que el LLM puede invocar cuando necesita información específica. El decorador `@tool` las registra automáticamente y el modelo puede decidir cuándo usarlas basándose en la descripción.

### 5.3. Nodo de Modelo (LLM Node)

El nodo principal que procesa los mensajes del usuario y decide qué hacer:

```python
def call_model(state: State):
    prompt = """
        You are a task assistant. You are responsible for helping the user to remember their tasks.
        You will be given a list of tasks depending on the date.

        === IMPORTANT RULES ===
        - You will always respond in Spanish.
        - You will always use the tools to get the tasks and the current date.
        - You will always respond in a friendly and helpful tone.
        """
    
    summary = state.get("summary", "")
    
    if summary:
        system_message = f"Summary of conversation earlier: {summary}"
        messages = [SystemMessage(content=prompt)] + [SystemMessage(content=system_message)] + state["messages"]
    else:
        messages = [SystemMessage(content=prompt)] + state["messages"]
    
    response = model.invoke(messages)
    return {"messages": response}
```

**Explicación**: Este nodo:
- Construye el contexto incluyendo el resumen si existe
- Invoca el modelo LLM con el historial completo
- Retorna la respuesta del modelo para actualizar el estado

### 5.4. Nodo de Resumen (Summarization Node)

Cuando la conversación se vuelve muy larga, resumimos el historial:

```python
def summarize_conversation(state: State):
    summary = state.get("summary", "")
    
    if summary:
        summary_message = (
            f"This is summary of the conversation to date: {summary}\n\n"
            "Extend the summary by taking into account the new messages above:"
        )
    else:
        summary_message = "Create a summary of the conversation above:"
    
    messages = state["messages"] + [HumanMessage(content=summary_message)]
    response = model.invoke(messages)
    
    # Mantener solo los 2 mensajes más recientes
    delete_messages = [RemoveMessage(id=m.id) for m in state["messages"][:-2]]
    return {"summary": response.content, "messages": delete_messages}
```

**Explicación**: Este nodo:
- Crea un resumen incremental si ya existe uno previo
- Genera un nuevo resumen si es la primera vez
- Elimina mensajes antiguos manteniendo solo los más recientes
- Actualiza el estado con el nuevo resumen

### 5.5. Arista Condicional (Conditional Edge)

Decide cuándo resumir la conversación:

```python
def should_continue(state: State) -> Literal["summarize_conversation", "task_assistant"]:
    """Return the next node to execute."""
    messages = state["messages"]
    
    # Si hay más de 6 mensajes, resumimos
    if len(messages) > 6:
        return "summarize_conversation"
    
    return "task_assistant"
```

**Explicación**: Esta función evalúa el estado actual y decide qué nodo ejecutar a continuación. Es una **arista condicional** que permite crear flujos dinámicos basados en condiciones.

### 5.6. Construcción del Grafo

Finalmente, conectamos todos los nodos para crear el flujo completo:

```python
workflow = StateGraph(State)

# Agregar nodos
workflow.add_node("initialize", initialize_conversation)
workflow.add_node("task_assistant", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.add_node("summarize_conversation", summarize_conversation)

# Definir el punto de entrada
workflow.add_edge(START, "initialize")

# Arista condicional después de inicializar
workflow.add_conditional_edges("initialize", should_continue)

# Después de resumir, volver al asistente
workflow.add_edge("summarize_conversation", "task_assistant")

# Si el modelo llama una herramienta, ejecutarla
workflow.add_edge("tools", "task_assistant")
workflow.add_conditional_edges("task_assistant", tools_condition)

# Finalizar cuando el asistente responde
workflow.add_edge("task_assistant", END)

# Compilar el grafo
graph = workflow.compile()
```

**Explicación**: 
- `StateGraph` crea el contenedor del grafo
- `add_node` registra cada función como un nodo
- `add_edge` crea conexiones directas entre nodos
- `add_conditional_edges` permite rutas dinámicas basadas en condiciones
- `tools_condition` es una función predefinida que detecta si el modelo quiere usar herramientas
- `compile()` convierte el grafo en una aplicación ejecutable

### Flujo de Ejecución

El siguiente diagrama muestra visualmente el flujo completo del agente:

![Diagrama del grafo de LangGraph](graph.png)

## 6. Conclusión

Este tutorial te ha introducido a los conceptos fundamentales de LangGraph mediante un ejemplo práctico de un asistente de tareas. Has aprendido:

- ✅ Cómo definir un estado personalizado para tu agente
- ✅ Cómo crear y usar herramientas (tools) para extender las capacidades del LLM
- ✅ Cómo implementar gestión de memoria mediante resumen de conversaciones
- ✅ Cómo construir grafos con flujos condicionales
- ✅ Cómo conectar nodos para crear un flujo de ejecución coherente

LangGraph te proporciona el control total sobre la lógica de tu agente mientras abstrae la complejidad de manejar el estado y las transiciones. Con estos fundamentos, puedes construir agentes más complejos que resuelvan problemas reales.

### Próximos Pasos

- Experimenta modificando las reglas del prompt
- Agrega más herramientas para extender las capacidades
- Implementa persistencia de estado para mantener conversaciones entre sesiones
- Explora LangSmith para debugging y observabilidad

### Recursos Adicionales

- [Documentación oficial de LangGraph](https://langchain-ai.github.io/langgraph/)
- [Artículo: Conceptos de LangGraph](https://jorgecastrillo.blog/construyendo-agentes-de-ia-con-langchain-y-langgraph-conceptos/)
- [LangChain Academy](https://www.langchain.com/academy) - Curso gratuito sobre construcción de agentes

---

**Nota**: Asegúrate de tener configurada tu variable de entorno `OPENAI_API_KEY` antes de ejecutar el código.
