# imports
import os 
from dotenv import load_dotenv
from typing import Annotated, TypedDict, List, Sequence
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# import vector brain
from pathlib import Path
from sys import path
root  = Path(__file__).resolve().parent.parent 
print(root)
path.append(str(root))
from brain.vector_brain import Vector_Brain 

# import the retriever
from brain.retriever import get_verified_context 

# load environment variables
load_dotenv()

######## create the agent state
class AgentState(TypedDict):
    # ensure new messages are appended to the history
    messages: Annotated[List[BaseMessage] ,add_messages]
    # keep track of verified claims
    verified_claims: list[str]


########## Create the tools
# Inintialize the vector brain
brain = Vector_Brain()
vector_db = brain.get_vector_db()

@tool
def search_resume(query:str):
    """
    Search User's resume for specific skills or experience. 
    This tool uses Query Expansion and Semantic Reranking to find the most 
    accurate evidence.
    """
    # get relevent context 
    docs = get_verified_context(query=query, vector_db=vector_db, rank_threshold=.7)

    if isinstance(docs, str):
        return docs 

    formatted_results = "\n\n".join([
        f"[Relevance: {doc.metadata.get('reranked_score', 'N/A')}] \n{doc.page_content}"
    for doc in docs])
    
    return f"Verified Resume Evidence:\n{formatted_results}"

tools = [search_resume]

######## LLM setup
# llm = ChatGoogleGenerativeAI(
#     model = "gemini-3.1-pro-preview",
#     temperature=0    
# )
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_retries=2
)

# Bind llm with the tool
llm_with_tools = llm.bind_tools(tools=tools)

######## Defined the nodes
def call_model(state: AgentState):
    """Reasoning node: Decides what information is needed."""
    # system_prompt = (
    #     "You are the Career Architect Agent. Your job is to analyze job descriptions "
    #     "and find specific evidence in user's resume to support an application. "
    #     "Use the 'search_resume' tool for every skill requirement. "
    #     "Only claim a skill if the tool returns verified evidence with a high score."
    # )
    system_prompt = (
        """You are the Autonomous Career Architect. Your goal is to extract relevent skills from job descriptions then
        query the users resume with the 'search_resume' tool to find evidence of extracted skills in their resume 
        If you find evidence, explain how it fits. If you don't, be honest."""
    )

    messages  = [{"role":"system", "content":system_prompt}] + state["messages"]
    response = llm_with_tools.invoke(messages)

    return {"messages":[response]}


###### Define the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))

# Build Edges
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")
# workflow.add_edge("agent", END)


# complie
career_agent = workflow.compile()

if __name__ == "__main__":

    job_post = """Work at AI Digest
        We're hiring a Member of Technical Staff to help us build and study the AI Village.

        The position is remote, and the salary range is ~$150-200k.

        To express interest, you can fill this form. If you have questions, feel free to get in touch.

        About AI Digest
        We build interactive AI demos and explainers to help make sense of the future. We're a team of three.

        Our primary project is AI Village: we give frontier AI agents a computer, put them in a group chat, and run them on long-term open-ended goals like "Choose a charity and raise as much money as you can for it." The whole thing is livestreamed and runs for four hours a day.

        See Daniel Kokotajlo's pitch for the AI Village and the Village blog for more info.

        We're hiring an additional member of technical staff to help us scale up the Village, demonstrate the frontier of long-horizon agentic capabilities, and study the behaviour of models to surface insights about current and future capabilities, behaviours, and emergent dynamics.

        About you
        We're looking for someone who is:
        Generally very competent

        A great engineer – ideally is a strong web dev, has worked with LLMs some and ideally would bring good judgement on how best to elicit agentic capabilities

        Has or could quickly develop good judgment on what’s important for how AI goes, especially with respect to the village

        Has good epistemics – fits with an org culture of trying to figure out what’s true while moving fast

        Action-oriented – down to do lots of things even if outside your previous wheelhouse, with a bias for action. Once you settle in, you'll likely work fairly independently and with little code review/oversight

        Super interested in AI!

        Optional nice-to-haves
        It'd be useful to know if these apply to you:

        Cares deeply about AI going well

        Good at designing + building great UX (if so, you could do this for the village and other AI Digest demos)

        Thinks ASI within a decade is plausible and that the impacts will be transformative and potentially negative

        Good writer (if so, you could flex into writing Village blogposts, or future AI Digest explainers)

        Existing large audience, e.g. on social media (if so, you could help with that)

        If this sounds like you, please fill out the form and we'll get back to you soon!

    """

   
    content = f"Analyze this job and match my skills: {job_post}"
    messages: List[BaseMessage] = [HumanMessage(content=content)]
    inputs: AgentState = {"messages": messages, "verified_claims": []}

    for chunk in career_agent.stream(inputs, stream_mode="values"):
        message = chunk["messages"][-1]
        message.pretty_print()
 