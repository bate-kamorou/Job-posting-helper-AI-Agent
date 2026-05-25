from dotenv import load_dotenv
from typing import Annotated, TypedDict, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_cerebras import ChatCerebras
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

# import vector brain
from pathlib import Path
from sys import path
root  = Path(__file__).resolve().parent.parent 
print(root)
path.append(str(root))
from brain.vector_brain import Vector_Brain 

# import the retriever
from brain.retriever import SkillValidator 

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
brain = Vector_Brain("./chroma_db_3")
vector_db = brain.get_vector_db()

@tool
def search_resume(query:str):
    """
    Search User's resume for specific skills or experience. 
    This tool uses Query Expansion and Semantic Reranking to find the most 
    accurate evidence.
    """
    # get relevent context 
    skill_validator  = SkillValidator()
    docs = skill_validator.get_verified_context(query=query, vector_db=vector_db, rank_threshold=.5)

    if isinstance(docs, str):
        return docs 

    formatted_results = "\n\n".join([
        f"[Relevance: {doc.metadata.get('rerank_score', 'N/A')}] \n{doc.page_content}"
    for doc in docs])
    
    return f"Verified Resume Evidence:\n{formatted_results}"

tools = [search_resume]

##### LLM setup
llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash-lite",
    temperature=0    
)


# llm = ChatGroq(
#     model="openai/gpt-oss-120b",
#     temperature=0.0,
#     max_retries=2
# )


# llm = ChatCerebras(
#     model="zai-glm-4.7", 
#     temperature=0.0,

# )
# Bind llm with the tool
llm_with_tools = llm.bind_tools(tools=tools)

######## Search Resume the node
def call_model(state: AgentState):
    """Reasoning node: Decides what information is needed."""

    system_prompt = (
        """
        You are the Autonomous Career Architect. Your goal is to extract in a list essential skills from a job descriptions then
        query the user's resume with the list of skills using the 'search_resume' tool.\n
        1. Extract skills.\n
        2. Search for evidence.\n
        3. After receiving tool results, provide a final technical assessment on how the evidence fit the required skills. If no evidence is found be honset.\n
        4. If you see a 'Verified Resume Evidence' message, your only job is to refer to it to write the final assessment . Do not call the tool again.
        5. Your final technical assessment summary will be automatically handed over to our 'Professional Writer' node to draft the application cover letter.
        DO NOT HALLUCINATE OR MAKE UP THINGS. ONLY REFER TO THE PROVIDED EVIDENCE. """
    )

    sys_message = SystemMessage(content=system_prompt)
    messages  = [sys_message] + state["messages"]
    print(f"⚠️📲 LLm call :{llm.get_name(name="Orchestration LLM")}")
    response = llm_with_tools.invoke(messages)
    

    return {"messages": [response]}


############ Drafting logic

Writer_llm =  ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash-lite",
    temperature=.7   
)

###### Drafting node
def drafting_node(state:AgentState):
    """Takes the verified evidence analysis and draft a tailored cover letter"""

    # Get the final message that contains the final technical assesement content
    analysis = state["messages"][-1].content

    # construct the writer instruction prompt
    prompt = f"""
    ACT AS: An Expert Technical Career Coach.
    INPUT: A technical match assessment between a candidate and a job.
    ASSESSMENT DATA:
    {analysis}
    TASK:
    Draft a high-conversion, professional Cover Letter (max 300 words).
    - Use a 'Show, Don't Tell' approach.
    - Reference the SPECIFIC verified evidence (e.g., mention the Google AI Agent Intensive).
    - Maintain a confident, engineering-focused tone.
    - Address the 'Nice-to-haves' honestly but with a growth mindset.
    """

    draft = Writer_llm.invoke([HumanMessage(content=prompt)])

    # append the draft to the messages

    return {"messages":[draft]}


#################### Adding persistante memory 
#### setup db 
memory_connector_db = sqlite3.connect("career_architect.db", check_same_thread=False)
memory = SqliteSaver(memory_connector_db)


###### Define the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))
#add drafting node
workflow.add_node("drafter", drafting_node)

# Build Edges
workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    "agent", tools_condition,
    {
        "tools": "tools",   # if tool call exsist go to tool call
        "__end__": "drafter"# if no tool call go to drafter
    }
    )
workflow.add_edge("tools", "agent")
# workflow.add_edge("agent", "drafter")
workflow.add_edge("drafter", END)


# complie
career_agent = workflow.compile(
    checkpointer=memory,
    interrupt_before=["drafter"]
)

if __name__ == "__main__":

    with open("data/jobs-descriptions.txt", "r") as job_description:
        job_post = job_description.read()

    content = f"Analyze this job and match my skills: {job_post}"
    messages: List[BaseMessage] = [HumanMessage(content=content)]
    inputs: AgentState = {"messages": messages, "verified_claims": []}

    # Running with persistence
    # a unique thread_id represents one job application session
    config_dict = {"configurable": {"thread_id": "F-Bridge-Africa"}}
    config  = RunnableConfig(configurable=config_dict["configurable"])

    # STEP 1 :Run the analysis
    print("🚀🚀🚀 <------------------------- Starting Analysis.... ----------------------------->")
    for event in career_agent.stream(input=inputs, config=config, stream_mode="values"):
        # The agent will run the analysis then stop when it hit's the drafter node
        pass

    # STEP 2: Human gate
    # You can now inspect state["messages"] to see the technical match.
    # In a real app, this would be a "Review" screen in Streamlit.
    
    # Ask  for Human approval before proceeding 
    user_approval = input("\n✅ Evidence found. Proceed to drafting? (y/n): ")

    # Check if approved or not
    if user_approval.lower() == "y":
        # --- STEP 3: Resume the graph ---
        print("✍️ <--------------------- Drafting high-impact letter... ----------------------------->")
        for event in career_agent.stream(None, config, stream_mode="values"):
            if "messages" in event:
                last_message = event["messages"][-1]

                if isinstance(last_message, AIMessage) and not last_message.tool_calls :
                    print("\n\n", last_message.content) 
    else:
        print("🚩🚩🚩 USER DIDN'T APPROVE THE ANALYSIS AFTER VERIFICATIONS OF THE EVIDENCE, COVER LETTER IS NOT DRAFTED")