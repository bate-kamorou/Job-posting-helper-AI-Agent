import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.agent.orchestration import career_agent, AgentState
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from typing import List
import re
from langchain_core.runnables import RunnableConfig
import sqlite3


############### page configuration
# st.set_page_config(page_title="Career Architect Ai", page_icon="🤖🧑‍🏭")

# # give the page a title
# st.title("🤖 Autonomous Career Architect")

# # Initialise the state of the agent
# if "thread_id" not in st.session_state:
#     st.session_state.thread_id = "job_app_1"

# if "config" not in st.session_state:
#     st.session_state.config = {"configurable": {"thread_id":st.session_state.thread_id}}

# job_post = st.text_area(label="Paste Job Description Here...", height=200)
# analyse_btn  = st.button("Analyse & Search Evidence")

# # extract score for visualization
# def get_match_data(messages):
#     """Extract relevance score from tool messages in history."""
#     score = []
#     for message in messages:
#         if hasattr(message, "content") and "Verified Resume Evidence:" in message.content:
#             # parse to pull relevence scores from the tool output
#             matches = re.findall(r"Relevance: ([\d.]+)", message.content)
#             for match in matches:
#                 score.append(float(match))
#     return score

# if analyse_btn and job_post:
#     with st.spinner(text="Brain is analysing and reranking...", show_time=True):
#         messages : List[BaseMessage] = [HumanMessage(content=f"Analyze this:{job_post}")]
#         inputs: AgentState = {"messages": messages, "verified_claims": []}

#         for event in career_agent.stream(inputs, st.session_state.config,stream_mode="values"):
#             pass
#         st.success("<------- Analysis completed-------->")

# # Display Findings & Visualization
# state = career_agent.get_state(st.session_state.config)
# messages = state.values.get("messages", [])

# if messages:
#     last_message = messages[-1]

#     if last_message.content and not  hasattr (last_message, "tool_calls"):
#         st.info("### Technical Match Summary")
#         st.write(last_message.content)

#         # Visualization Logic
#         scores  = get_match_data(messages=messages)
#         if scores:
#             st.subheader("📊 Skills Match Confidence")
#             df = pd.DataFrame({"Matche Score":scores})
#             st.bar_chart(df)
#             st.caption("Higher scores indicate stronger verified evidence found in your resume.")


#         # Human Gate
#         if st.button("✅ Approve & Draft Cover Letter"):
#            with st.spinner("Writing professional cover letter..."):
#                for event in career_agent.stream(None, st.session_state.config, stream_mode="values"):
#                    pass
#                final_state = career_agent.get_state(st.session_state.config)
#                draft = final_state.values["messages"][-1]
#                st.success("Draft Generated!")
#                st.text_area("Final Cover Letter", value=draft, height=400)

#######################################333
 

# from orchestration import career_agent 

# st.set_page_config(page_title="Career Architect AI", page_icon="🤖", layout="wide")

# st.title("🤖 Autonomous Career Architect")
# st.markdown("Paste a job description below to verify your skills and build your application.")

# # 1. Initialize Persistent Session States
# if "thread_id" not in st.session_state:
#     st.session_state.thread_id = "knowbridge_institute_001" # Unique ID per application thread
# if "config" not in st.session_state:
#     st.session_state.config = RunnableConfig(configurable={"thread_id": st.session_state.thread_id})
# if "graph_paused" not in st.session_state:
#     st.session_state.graph_paused = False

# # thread_id = "knowbridge_institute_001"
# # config_dict = {"configurable": {"thread_id": thread_id}}
# # st.session_state.config  = RunnableConfig(configurable=config_dict["configurable"])

# # Helper function to extract scores from history
# def get_match_data(messages):
#     scores = []
#     for msg in messages:
#         if hasattr(msg, "content") and "Verified Resume Evidence:" in msg.content:
#             matches = re.findall(r"Relevance: ([\d.]+)", msg.content)
#             for m in matches:
#                 scores.append(float(m))
#     return scores

# # 2. Main Layout Split
# col1, col2 = st.columns([1, 1])

# with col1:
#     st.subheader("📋 Job Posting")
#     job_post = st.text_area("Paste Job Requirements Here", height=350)
#     analyze_btn = st.button("🔍 Step 1: Run Verification Engine", use_container_width=True)

# # 3. Step 1: Trigger the Analysis Loop
# if analyze_btn and job_post:
#     st.session_state.graph_paused = False # Reset state for a new run
    
#     with st.spinner("Analyzing requirements and searching vector database..."):
#         inputs:AgentState = {"messages": [HumanMessage(content=f"Analyze this job and match my skills: {job_post}")], "verified_claims": []}
        
#         # This will run until it hits the interrupt_before=["drafter"] point
#         for event in career_agent.stream(inputs, st.session_state.config, stream_mode="values"):
#             pass
        
#         st.session_state.graph_paused = True
#         st.rerun() # Refresh UI to show the results and the approval gate

# # 4. Step 2: Handle the Interrupted State (The Human Gate)
# if st.session_state.graph_paused:
#     # Fetch the current state from the database checkpointer
#     current_state = career_agent.get_state(st.session_state.config)
#     messages = current_state.values.get("messages", [])
    
#     if messages:
#         # Find the last message from the agent (which contains the Technical Match Analysis)
#         last_ai_message = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
        
#         with col2:
#             st.subheader("📊 Match Evidence & Human Gate")
            
#             # Show Chart
#             scores = get_match_data(messages)
#             if scores:
#                 df = pd.DataFrame({'Match Confidence': scores})
#                 st.bar_chart(df)
            
#             # Show Text Analysis
#             if last_ai_message:
#                 with st.expander("📄 View Detailed Technical Match Summary", expanded=True):
#                     st.markdown(last_ai_message.content)
            
#             st.warning("🚨 **Graph Interrupted:** Review the evidence above before generating application assets.")
            
#             # The Gate Button
#             approve_btn = st.button("✅ Step 2: Approve & Draft Cover Letter", type="primary", use_container_width=True)
            
#             if approve_btn:
#                 with st.spinner("Resuming graph... Writing professional cover letter..."):
#                     # Resuming the graph: Pass None as input, LangGraph pulls the state from SqliteSaver
#                     for event in career_agent.stream(None, st.session_state.config, stream_mode="values"):
#                         pass
                    
#                     st.session_state.graph_paused = False # Graph finished successfully
#                     st.rerun()

# # 5. Step 3: Show Final Artifacts if Graph Completed Entirely
# current_state = career_agent.get_state(st.session_state.config)
# messages = current_state.values.get("messages", [])

# if messages and not st.session_state.graph_paused:
#     # If the last message is from the agent and we are not paused, it's the Cover Letter!
#     final_message = messages[-1]
#     if isinstance(final_message, AIMessage) and not final_message.tool_calls:
#         # Check if this is the final draft (should not contain the technical table text)
#         if "Technical Match" not in final_message.content and len(messages) > 3:
#             st.success("🎉 Tailored Cover Letter Successfully Engineered!")
#             st.text_area("Generated Cover Letter", value=final_message.content, height=450)

############################################

# import streamlit as st
# import pandas as pd
# import re
# import matplotlib.pyplot as plt
# import sqlite3
# from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
# from orchestration import career_agent

st.set_page_config(page_title="Career Architect AI", page_icon="🤖", layout="wide")

st.title("🤖 Autonomous Career Architect")
st.markdown("Verify your skills, visualize job alignment, and generate tailored application assets.")

# 1. Initialize Session States
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "knowbridge_institute_001"
if "config" not in st.session_state:
    st.session_state.config = RunnableConfig({"configurable": {"thread_id": st.session_state.thread_id}})
if "graph_paused" not in st.session_state:
    st.session_state.graph_paused = False

# Improved Robust Parser to extract query names and relevance scores
def get_match_dataframe(messages):
    """
    Parses the tool message history to build a clean DataFrame 
    mapping searched skills to their match relevance score.
    """
    data = []
    current_query = "Unknown Skill"
    
    for msg in messages:
        # Check tool execution queries to grab the skills searched
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.get("name") == "search_resume":
                    current_query = tc.get("args", {}).get("query", "Skill")
                    # Clean up long queries for visual presentation
                    if len(current_query) > 30:
                        current_query = current_query[:27] + "..."
                        
        # Check the tool outputs for the actual scores returned
        if isinstance(msg, ToolMessage) or (hasattr(msg, "content") and "Verified Resume Evidence:" in msg.content):
            content = msg.content
            # Regex to search for '[Relevance: 0.85]' or similar
            relevance_scores = [float(s) for s in re.findall(r"Relevance:\s*([\d.]+)", str(content))]
            if relevance_scores:
                # Take the highest matching score found for this specific query
                max_score = max(relevance_scores)
                data.append({"Skill / Requirement": current_query, "Match Confidence": max_score})
            else:
                # If tool returned no high-confidence evidence
                if "No high-confidence" in content or "No specific evidence" in content:
                    data.append({"Skill / Requirement": current_query, "Match Confidence": 0.0})
                    
    return pd.DataFrame(data)

# 2. Main Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📋 Job Posting")
    job_post = st.text_area("Paste Job Requirements Here (French or English)", height=350)
    analyze_btn = st.button("🔍 Step 1: Run Verification Engine", use_container_width=True)

# 3. Step 1 Action: Trigger the Analysis
if analyze_btn and job_post:
    st.session_state.graph_paused = False
    
    with st.spinner("Analyzing requirements and searching vector database..."):
        inputs:AgentState = {
            "messages": [HumanMessage(content=f"Analyze this job and match my skills: {job_post}")], 
            "verified_claims": []
        }
        
        # Run until the interrupt block before 'drafter'
        for event in career_agent.stream(inputs, st.session_state.config, stream_mode="values"):
            pass
        
        st.session_state.graph_paused = True
        st.rerun()

# 4. Step 2: Handle Interrupted State (The Human Gate)
if st.session_state.graph_paused:
    current_state = career_agent.get_state(st.session_state.config)
    messages = current_state.values.get("messages", [])
    
    if messages:
        last_ai_message = next((m for m in reversed(messages) if isinstance(m, AIMessage) and not m.tool_calls), None)
        
        with col2:
            st.subheader("📊 Match Evidence & Human Gate")
            
            # Matplotlib Visualisation implementation
            df_match = get_match_dataframe(messages)
            if not df_match.empty:
                fig, ax = plt.subplots(figsize=(6, 3.5))
                
                # Colors based on match strength
                colors = ['#2ecc71' if x >= 0.7 else '#f1c40f' if x >= 0.5 else '#e74c3c' for x in df_match['Match Confidence']]
                
                bars = ax.barh(df_match['Skill / Requirement'], df_match['Match Confidence'], color=colors, height=0.55)
                ax.set_xlim(0, 1.0)
                ax.set_xlabel('Match Score (0.0 - 1.0)', fontsize=9, fontweight='bold')
                ax.set_title('Engineered Skill Alignment Matrix', fontsize=11, fontweight='bold', pad=10)
                ax.xaxis.grid(True, linestyle='--', alpha=0.6)
                
                # Add text values to bars
                for bar in bars:
                    width = bar.get_width()
                    ax.text(width + 0.02, bar.get_y() + bar.get_height()/2, f'{width:.2f}', 
                            va='center', ha='left', fontsize=8, fontweight='bold')
                
                plt.tight_layout()
                st.pyplot(fig)
                plt.close() # Prevent memory leaks
            else:
                st.warning("No search patterns mapped to render visual stats.")

            # Show text match summary
            if last_ai_message:
                with st.expander("📄 View Detailed Technical Match Summary", expanded=True):
                    st.markdown(last_ai_message.content)
            
            st.warning("🚨 **Decision Required:** Do you approve the verified credentials for this role?")
            
            # Side-by-side action buttons
            gate_col1, gate_col2 = st.columns(2)
            
            with gate_col1:
                approve_btn = st.button("✅ Approve & Draft", type="primary", use_container_width=True)
            with gate_col2:
                disapprove_btn = st.button("❌ Disapprove & Archive", type="secondary", use_container_width=True)
            
            # Case 1: Human Approves
            if approve_btn:
                with st.spinner("Resuming execution... Drafting your cover letter..."):
                    for event in career_agent.stream(None, st.session_state.config, stream_mode="values"):
                        pass
                    st.session_state.graph_paused = False
                    st.rerun()
            
            # Case 2: Human Rejects (Clean thread reset)
            if disapprove_btn:
                # Remove this thread state from database so it doesn't stay locked
                try:
                    conn = sqlite3.connect("career_architect.db")
                    cursor = conn.cursor()
                    # Clean checkpoints for this thread
                    cursor.execute("DELETE FROM checkpoints WHERE thread_id = ?", (st.session_state.thread_id,))
                    cursor.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (st.session_state.thread_id,))
                    conn.commit()
                    conn.close()
                except Exception as e:
                    pass
                
                st.session_state.graph_paused = False
                st.error("🚫 **Application Terminated.** Match disapproved. Thread state cleared.")
                st.info("You can now modify your search queries or paste a new job description to try again.")

# 5. Step 3: Show Application Assets on Completion
current_state = career_agent.get_state(st.session_state.config)
messages = current_state.values.get("messages", [])

if messages and not st.session_state.graph_paused:
    final_message = messages[-1]
    if isinstance(final_message, AIMessage) and not final_message.tool_calls:
        # Ensure we are looking at the cover letter, not the initial analysis text
        if "Technical Match" not in final_message.content and len(messages) > 3:
            st.success("🎉 Tailored Cover Letter Successfully Engineered!")
            st.text_area("Generated Cover Letter", value=final_message.content, height=450)
            
            # Button to restart/clear for the next job
            if st.button("🧹 Clear and Analyze New Job"):
                try:
                    conn = sqlite3.connect("career_architect.db")
                    cursor = conn.cursor()
                    cursor.execute("DELETE FROM checkpoints WHERE thread_id = ?", (st.session_state.thread_id,))
                    cursor.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (st.session_state.thread_id,))
                    conn.commit()
                    conn.close()
                except:
                    pass
                st.session_state.graph_paused = False
                st.rerun()
