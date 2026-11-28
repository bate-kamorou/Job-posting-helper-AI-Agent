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
from pathlib import Path
import sys 
from src.agent.skills.humanizer_skill import  humanizer_skill


print("STARTED RUN")

root_path  = Path(__file__).resolve().parent.parent
print(root_path)
if str(root_path)  not in sys.path:
    sys.path.append(str(root_path))

from brain.vector_brain import Vector_Brain 
from brain.retriever import SkillValidator 
from src.security.guardrails import SecurityGuardrail

# load environment variables
load_dotenv()

######## create the agent state
class AgentState(TypedDict):
    """Execution state tracking agent context and conversation history"""
    # ensure new messages are appended to the history
    messages: Annotated[List[BaseMessage] ,add_messages]
    # keep track of verified claims
    verified_claims: list[str]

#####$$$  LOAD AGENT HUMANISER SKILL
def load_humainser_skill():
    """Dynamically loads the Humanizer agent skill from the markdown skill file."""
    if humanizer_skill:
        return humanizer_skill
    return """stripping out robotic cliches, rule-of-three triplets, superficial participle padding, and buzzwords
    to ensure the generated cover letter reads like an authentic, highly polished human engineering note"""

######### guardrail
def guardrail_node(state: AgentState):
    """
    Evaluates inputs prior to LLM/Tool execution.
    Halts graph immediately if validation checks fail.
    """
    print("🛡️ [GUARDRAIL NODE] Analyzing input parameters for security compliance...")
    
    # Extract the last incoming user message
    last_message = state["messages"][-1]
    user_text = last_message.content if isinstance(last_message.content, str) else str(last_message.content)
    
    guard = SecurityGuardrail()
    is_safe, reason = guard.validate_input(user_text)
    
    if not is_safe:
        print(f"🚨 [SECURITY REJECTION] {reason}")
        # Append security warning flag to bypass processing
        return {
            "messages": [AIMessage(content=f"⚠️ [Security Guardrail Alert] Run terminated: {reason}")]
        }
        
    print("✅ [GUARDRAIL NODE] Input safely validated.")
    return {"messages": []}

########### State graphe routing decision logic
def route_security_check(state: AgentState):
    """Determines whether to execute matching logic or abort immediately"""
    last_msg = state["messages"][-1]
    if "Security Guardrail Alert" in str(last_msg.content):
        return "blocked"
    return "safe"


########## Create the tools
# Inintialize the vector brain
@tool
def search_resume(original_queries:list[str], config:RunnableConfig):
    """
    Search User's resume vector database dynamically for specific skills or experiences 
    using Query Expansion and Semantic Reranking to find the most accurate evidence.
    """
    # Fetch the unique user thread ID from the active execution configuration
    thread_id = config.get("configurable", {}).get("thread_id", "default_session")
    persist_path = f"vector-stores/{thread_id}-db"

    print(f"🔍 [TOOL EXECUTION] Connecting to dynamic database session: {persist_path}")
    
    # instantiate the Vector Brain with the user's isolated  files
    vector_db = Vector_Brain(persist_path)
    if vector_db:
        brain = vector_db.get_vector_db()

    # get relevent context 
    skill_validator  = SkillValidator()
    docs = skill_validator.get_verified_context(original_queries=original_queries, vector_db=brain, num_samples=1, k=1, rank_threshold=.5)

    if isinstance(docs, str):
        return docs 

    formatted_results = "\n\n".join([
        f"[Relevance: {doc.metadata.get('rerank_score', 'N/A')}] \n{doc.page_content}"
    for doc in docs])
    
    return f"Verified Resume Evidence:\n{formatted_results}"

tools = [search_resume]

##### LLM setup
llm = ChatGoogleGenerativeAI(
    model = "gemini-3.1-flash-lite",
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

######## Search Resume node
def call_model(state: AgentState):
    """Reasoning node: Decides what information is needed."""

    system_prompt = (
        """
        You are the Autonomous Career Architect. Your goal is to extract  essential skills from a job descriptions as a list, then
        query the user's resume with the list of skills using the 'search_resume' tool.\n
        1. Extract skills.\n
        2. Search for evidence.\n
        3. After receiving tool results, provide a final technical assessment on how the evidence fit the required skills. If no evidence is found be honset.\n
        4. If you see a 'Verified Resume Evidence' message, your only job is to refer to it to write the final assessment . Do not call the tool again.
        5. When writing the final techinal assessment summary always start with these words "FINAL TECHNICAL ASSESSMENT SUMMARY"
        6. Make sure to always reponse in the language the job description is written in. 
        7. Your final technical assessment summary will be automatically handed over to our 'Professional Writer' node to draft the application cover letter.
        IMPORTANT RULE: IF THE SKILL ARE MORE THAN 10 ONLY RETURN THE MOST ESSENTIAL SKILLS IN THE LIST NEEDED FOR THE ROLE
        DO NOT HALLUCINATE OR MAKE UP THINGS. ONLY REFER TO THE PROVIDED EVIDENCE. """
    )

    sys_message = SystemMessage(content=system_prompt)
    messages  = [sys_message] + state["messages"]

    print(f"⚠️📲 LLm call :{llm.get_name(name="Orchestration LLM")}")
    response = llm_with_tools.invoke(messages)
    

    return {"messages": [response]}


############ Drafting logic

Writer_llm =  ChatGoogleGenerativeAI(
    model = "gemini-3.1-flash-lite",
    temperature=.7   
)

###### Drafting node
def drafting_node(state:AgentState):
    """Asset Generator Node: Translate matches into tailored cover letter"""

    # Get the final message that contains the final technical assesement content
    analysis = state["messages"][-1].content

    # load thre humaniser skill
    humaniser_skill_contente = load_humainser_skill()
    print("LOADING THE HUMANIZER SKILL")

    # construct the writer instruction prompt
    prompt = f"""
    ACT AS: An Expert Technical Career Coach.
    INPUT: A technical match assessment between a candidate and a job.
    ASSESSMENT DATA:
    {analysis}
    AGENT SKILL DEFINITION (HUMANISER SKILL):
    {humaniser_skill_contente}
    TASK:

    # Draft a high-conversion, professional Cover Letter (max 300 words).
    # - Use a 'Show, Don't Tell' approach.
    # - Reference the SPECIFIC verified evidence (e.g., mention the Google AI Agent Intensive).
    # - Maintain a confident, professional and focused tone.
    # - Address the 'Nice-to-haves' honestly but with a growth mindset.

    Draft a high-conversion, professional Cover Letter (max 300 words) adhering strictly to the Humanizer Skill constraints above.
    - Always start the cover letter with: 'COVER LETTER'
    - Reference specific verified experiences matching the candidate's actual credentials.
    - Always respond in the language that FINAL TECHNICAL ASSESSMENT SUMMARY is written in if you are not explicitily prompted to use a different language
    - Always start the cover letter with this words "COVER LETTER"
    """

    draft = Writer_llm.invoke([HumanMessage(content=prompt)])
    print(f"⚠️📲 LLm call :{Writer_llm.get_name(name="Drafter LLM")}")

    # append the draft to the messages
    return {"messages":[draft]}

# chat revision node
refiner_llm = ChatGoogleGenerativeAI(
                model="gemini-3.1-flash-lite", 
                temperature=.5)

def chat_revision_node(state:AgentState):
    """
    CHATTER NODE: Takes users feedback from the chat interface 
    and iteratively rewrite the existing cover letter draft.
    """
    print("🔄 [REVISION NODE REACHED] Refining cover letter based on user feedback...")

    humanizer_skill_content = load_humainser_skill()
    print("LOADING THE HUMANISER SKILL")
    
    system_prompt = SystemMessage(content=(
        "You are an Expert Technical Career Coach. Revise the generated "
        "cover letter based strictly on the user's specific feedback or edits. while maintaining the Humanizer Skill constraints:\n"
        f"{humanizer_skill_content} \n"
        "Maintain a confident tone."
        "Use a 'Show, Don't Tell' approach"
        "Maintain professional formatting and do not introduce unverified skills."
        "Just do the edits and nothing else no need for explaination or comments on what you are doing"
    ))
    
    messages = [system_prompt]+ state["messages"]
    response = refiner_llm.invoke(messages)
    print(f"⚠️📲 LLm call :{refiner_llm.get_name(name="Refiner LLM")}")
    return {"messages": [response]}

#################### Adding persistante memory 
#### setup db 
memory_connector_db = sqlite3.connect("career_architect.db", check_same_thread=False)
memory = SqliteSaver(memory_connector_db)


###### Define the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("guardrail", guardrail_node)
workflow.add_node("agent", call_model)
workflow.add_node("tools", ToolNode(tools))
workflow.add_node("drafter", drafting_node)
workflow.add_node("chatter", chat_revision_node)

# Build Edges
workflow.add_edge(START, "guardrail")
workflow.add_conditional_edges(
    "guardrail", route_security_check,
    {
        "safe":"agent",
        "blocked":END
    }
)
workflow.add_conditional_edges(
    "agent", tools_condition,
    {
        "tools": "tools",   # if tool call exsist go to tool call
        "__end__": "drafter"# if no tool call go to drafter
    }
    )
workflow.add_edge("tools", "agent")
workflow.add_edge("drafter", "chatter")
# have chatter loop back to itself as they may be a multi revision loop between user and agent 
workflow.add_edge("chatter", "chatter")


# complie with  with memory and human in the loop interruptions 
career_agent = workflow.compile(
    checkpointer=memory,
    interrupt_before=["drafter", "chatter"]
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