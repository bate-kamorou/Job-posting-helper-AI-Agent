
# import os
# from typing import Annotated, TypedDict, List
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
# from langchain_core.tools import tool
# from langgraph.graph import StateGraph, END, START
# from langgraph.graph.message import add_messages
# from langgraph.prebuilt import ToolNode, tools_condition

# # Import your existing Vector_Brain logic
# from vector_db import Vector_Brain

# # 1. Setup State
# class AgentState(TypedDict):
#     """The state of our career agent, maintaining message history."""
#     messages: Annotated[List[BaseMessage], add_messages]

# # 2. Define Custom Tools
# # We wrap your Vector_Brain in a LangChain @tool decorator
# brain = Vector_Brain()

# @tool
# def search_resume(query: str):
#     """
#     Searches Bate Kamorou's professional history, certifications, and skills.
#     Use this to verify if Bate has specific experience or credentials mentioned in a job post.
#     """
#     # Using your existing threshold-based retrieval logic
#     results = brain.retrieve(query, k=5, threshold=0.6)
#     if not results:
#         return "No specific evidence found in the resume for this query."
    
#     context = "\n".join([doc.page_content for doc, score in results])
#     return f"Relevant Resume Findings:\n{context}"

# tools = [search_resume]
# tool_node = ToolNode(tools)

# # 3. Initialize LLM with Tool Binding
# # Using Gemini 2.5 Flash for high-speed reasoning
# llm = ChatGoogleGenerativeAI(
#     model="gemini-2.5-flash-preview-09-2025",
#     temperature=0, # Greedy decoding for factual accuracy
#     google_api_key=os.getenv("GOOGLE_API_KEY")
# )
# model_with_tools = llm.bind_tools(tools)

# # 4. Define Graph Nodes
# def call_model(state: AgentState):
#     """Node to let the LLM decide what to do next."""
#     messages = state["messages"]
#     # System instruction to keep the agent focused on the 'Architect' persona
#     system_prompt = (
#         "You are the Autonomous Career Architect. Your goal is to map a user's resume "
#         "to a job description. Use the 'search_resume' tool to find evidence of skills. "
#         "If you find evidence, explain how it fits. If you don't, be honest."
#     )
#     if not any(isinstance(m, HumanMessage) and m.content == system_prompt for m in messages):
#         messages = [HumanMessage(content=system_prompt)] + messages
        
#     response = model_with_tools.invoke(messages)
#     return {"messages": [response]}

# # 5. Build the Graph
# workflow = StateGraph(AgentState)

# # Add nodes
# workflow.add_node("agent", call_model)
# workflow.add_node("tools", tool_node)

# # Set entry point
# workflow.set_entry_point("agent")

# # Add conditional edges for the ReAct loop
# workflow.add_conditional_edges(
#     "agent",
#     tools_condition, # Built-in: checks if AIMessage has tool_calls
# )

# # After tools run, we always go back to the agent to summarize findings
# workflow.add_edge("tools", "agent")

# # Compile the graph
# career_agent = workflow.compile()

# # Example Execution
# if __name__ == "__main__":
#     job_desc = "We are looking for an AI Specialist with Hugging Face and IBM certifications."
#     inputs = {"messages": [HumanMessage(content=f"Analyze this job and find matches: {job_desc}")]}
    
#     print("--- Starting Agentic Loop ---")
#     for chunk in career_agent.stream(inputs, stream_mode="values"):
#         last_msg = chunk["messages"][-1]
#         if isinstance(last_msg, AIMessage) and last_msg.content:
#             print(f"\nArchitect: {last_msg.content}")
#         elif hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
#             print(f"\n[System]: Searching resume for {last_msg.tool_calls[0]['args']}...")




# # ... (Previous imports)
# from src.brain.reranker import SemanticReranker

# reranker = SemanticReranker()

# def validation_node(state: AgentState):
#     """
#     This node takes the retrieved chunks, reranks them, and 
#     performs the final 'LLM-as-a-Judge' validation.
#     """
#     messages = state["messages"]
#     last_message = messages[-1] # This would be the output from the tool
    
#     # Logic: 
#     # 1. Take the chunks from the tool output
#     # 2. Run reranker.rerank(query, chunks, threshold=0.6)
#     # 3. If list is empty -> Return 'No valid evidence found'
#     # 4. If list has items -> Run Judge (YES/NO) on the top chunk
    
#     # For now, we will return the 'Validated' state
#     return {"messages": [AIMessage(content="Evidence validated through semantic reranking.")]}

# # Update your Graph
# workflow.add_node("validate", validation_node)

# # NEW FLOW: agent -> tools -> validate -> agent
# workflow.add_edge("tools", "validate")
# workflow.add_edge("validate", "agent")