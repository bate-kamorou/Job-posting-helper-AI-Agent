import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.agent.orchestration import career_agent, AgentState
from langchain_core.messages import  HumanMessage, AIMessage, ToolMessage 
import re
from langchain_core.runnables import RunnableConfig
import uuid
from src.brain.vector_brain import Vector_Brain
from evals.evaluator import AgentEvaluator
 

# ==========================================
# MULTI-TENANT CONFIGURATION & CORE ENGINE
# ==========================================
st.set_page_config(page_title="JOB Aid AI Engine", page_icon="💼", layout="wide")
st.title("💼 JOBS Posting Helper AI Agent")
st.markdown("""An end-to-end multi-agent system executing query expansion, semantic verification, and human-in-the-loop chat refinement that help users assess their skills for a given role, draft and polish their cover letter for the role.
 .While getting an honest feedback on their lack/ limitation for the role and a clear track measuring the cost of each the interaction""")

# Initialize core variables that are presisted across state refreshes
if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
if "config" not in st.session_state:
    st.session_state.config = RunnableConfig({"configurable": {"thread_id": st.session_state.thread_id}})
if "graph_paused" not in st.session_state:
    st.session_state.graph_paused = False
if "resume_processed" not in st.session_state:
    st.session_state.resume_processed = False
if "session_index" not in  st.session_state:
    st.session_state.session_index = 0 
if "eval_report" not in st.session_state:
    st.session_state.eval_report  = None
if "rerun_done" not in st.session_state:
    st.session_state.rerun_done = False 

# Intialize the brain to a unique thread it to evite data leakeage
vector_brain = Vector_Brain(persist_directory="vector-stores/"+ st.session_state.thread_id + "-db")

# Workspace Hard-Reset Utility
def clear_workspace():
    """Wipes session targets and components cleanly by modifying keys."""

    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state.config = RunnableConfig({"configurable": {"thread_id": st.session_state.thread_id}})
    st.session_state.graph_paused = False
    st.session_state.resume_processed = False
    st.session_state.session_index =+ 1
    print("✅ WORKSPACE SUCCESSFULLY CLEARED")

# Safe text extraction
def extract_text_content(content) -> str:
    """
    Safely extract plain text from Langchain message contents.
    Handel both legacy raw string and modern block-structured formats
    (list of dicts returned by advanced multimodel/multiturn  APIs)
    """

    if isinstance(content, str):
        return content
    
    if isinstance(content, list):
        text_blocks = []
        for block in content:
            if isinstance(block, dict):
                if "text" in block:
                    text_blocks.append(block["text"])
                if "content" in block:
                    text_blocks.append(block["content"])
            elif isinstance(block , str):
                text_blocks.append(block)
        return "".join(text_blocks).strip()
    
    return str(content) if content is not None else ""
            

# Parser to map search queries to match matrix numbers
def get_match_dataframe(messages):
    data = []
    current_query = "Target Matrix Core"
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.get("name") == "search_resume":
                    current_query = tc.get("args", {}).get("query", "Skill")
                    if len(current_query) > 35: current_query = current_query[:32] + "..."
        if isinstance(msg, ToolMessage) or (hasattr(msg, "content") and msg.content and "Verified Resume" in msg.content):
            content =  extract_text_content(msg.content) # msg.content if isinstance(msg.content, str) else str(msg.content)
            scores = [float(s) for s in re.findall(r"(?:relevance|score)[:\s]*([\d.]+)", content, re.IGNORECASE)]
            if scores:
                data.append({"Skill / Requirement": current_query, "Match Confidence": max(scores)})
            elif "No specific evidenced" in content:
                data.append({"Skill / Requirement": current_query, "Match Confidence": 0.0})
    if not data: return pd.DataFrame(columns=["Skill / Requirement", "Match Confidence"])
    return pd.DataFrame(data).groupby("Skill / Requirement", as_index=False)["Match Confidence"].max()


# ==========================================
# DASHBOARD INTERFACE LAYOUT
# ==========================================
col1, col2 = st.columns([2, 3])

# --- LEFT MODULE: USER DATA & JOB POST CAPTURE ---
with col1:
    st.subheader("📁 1. Candidate Context")
    uploaded_file = st.file_uploader("Upload your CV / Resume (PDF, TXT)", 
                                     type=["txt","pdf"], 
                                     key=f"uploader_{st.session_state.session_index}")
    
    if uploaded_file  and not st.session_state.resume_processed:
        with st.spinner("Extracting contents and loading local Vector Brain..."):
            if uploaded_file.type == "application/pdf":
            
                try:
                    vector_brain.process_and_store(uploaded_resume=uploaded_file,
                                                                    source_name=uploaded_file.name,
                                                                    type="job aid Ai agent ")
                    st.session_state.resume_processed = True
                    st.success("✅ Vector Brain compiled for your session data!")
                except Exception as e:
                    st.error(f"🚩 ERROR PROCESSING AND STORING RESUME EMBEDDING VECTORS: {e}")
                    print(f"🚩 ERROR PROCESSING AND STORING EMBEDDING VECTORS : {e}")
            else:
                st.error("⚠️ ERROR: Only PDF resume parsing is currently supported.")
                print("⚠️ ERROR: Only PDF resume parsing is currently supported.")

           
    st.subheader("📋 2. Target Job Requirements")
    # Tied directly to st.session_state via key="job_input_box" to ensure full deletion on reset
    job_post = st.text_area("Paste target position announcements here", 
                            height=350, 
                            key=f"job_input_{st.session_state.session_index}")
    
    
    # ensure the state of the graphe is empty and their no stored message yet in the current agent loop
    current_state = career_agent.get_state(st.session_state.config)
    graph_messages = current_state.values.get("messages", [])

    if not graph_messages:

        # ensure that the resume is processed and that the job posting is well loaded before running the agent 
        run_allowed = st.session_state.resume_processed and len(job_post) > 100
        
        # refresh  the page once so  the button is clickable when document is loaded
        st.session_state.graph_paused = False
        if not st.session_state.rerun_done:
            st.session_state.rerun_done = True
            st.rerun()
        
        if st.button("Execute Agent Orchestration Pipeline", type="primary" ,icon="🚀" ,use_container_width=True, disabled=not run_allowed, key="run agent pipeline", shortcut="Enter" ):
           
            with st.spinner("Orchestrating agent network loops..."):
                inputs:AgentState = {"messages": [HumanMessage(content=f"Analyze this job: {job_post}")], "verified_claims": []}
                for event in career_agent.stream(inputs, st.session_state.config, stream_mode="values"):
                    pass
                st.session_state.graph_paused = True
                st.rerun()

        if not st.session_state.resume_processed:
            st.caption("⚠️ Please upload a resume file in the 📁 1. Candidate Context field above, then paste the job description in the 📋 2. Target Job Requirements to activate the Agent engine.")
    else:
        st.button("🧹 Clear Workspace & Reset Dashboard", type="secondary", use_container_width=True, on_click=clear_workspace, key="clear-workspace")
            


# --- RIGHT MODULE: REVERSIBLE ANALYSIS AND LIVE CONVERSATION GATE ---
with col2:
    if graph_messages:
        last_ai_message = next((message for message in reversed(graph_messages) if isinstance(message, AIMessage) and not message.tool_calls), None)
        print("LAST AI MESSAGE FROM GRAPHE BEFORE THE GUARDRAIL NODE I ACTIVATED", last_ai_message)
        last_ai_text = extract_text_content(last_ai_message.content) if last_ai_message else ""

        # Detect if the security guardrail node is executed during run
        is_security_alert = "Security Guardrail Alert" in last_ai_text or "Security Rejection" in last_ai_text 

        if is_security_alert:
            st.error("🛡️ **Security Guardrail Active**")

            st.markdown(
                f"""
                <div style="background-color: #fff2f2; border-left: 5px solid #e74c3c; padding: 16px; border-radius: 8px; margin-bottom: 16px;">
                    <h4 style="color: #c0392b; margin-top: 0; margin-bottom: 8px;">⚠️ Request Terminated</h4>
                </div>
                """, 
                unsafe_allow_html=True

            )
            st.warning("💡 **What happened?** The Security Gatekeeper detected an injection pattern, malicious instructions, or length anomaly in your request and aborted execution before reaching the model or tools.")
            if st.button("🧹 Reset Workspace & Try Safe Input", type="primary", use_container_width=True, key="reset-workspace"):
                clear_workspace()
                st.rerun()

        else:
            st.subheader("📊 Execution Matrix Outputs")
            
            # A. Always Display Alignment Visuals
            df_match = get_match_dataframe(graph_messages)
            if not df_match.empty:
                df_match = df_match.sort_values(by="Match Confidence", ascending=True) # type:ignore
                fig, ax = plt.subplots(figsize=(6, max(2.2, len(df_match) * 0.45)))
                colors = ['#2ecc71' if x >= 0.7 else '#f1c40f' if x >= 0.5 else '#e74c3c' for x in df_match['Match Confidence']]
                bars = ax.barh(df_match['Skill / Requirement'], df_match['Match Confidence'], color=colors, height=0.5)
                ax.set_xlim(0, 1.05)
                ax.xaxis.grid(True, linestyle='--', alpha=0.5)
                for bar in bars:
                    w = bar.get_width()
                    ax.text(w + 0.02, bar.get_y() + bar.get_height()/2, f'{w:.2f}', va='center', fontsize=8, fontweight='bold')
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else :
                st.warning("No search patterns mapped to render visual stats.")

        # B. Technical Summary Extender
        if last_ai_message:
            # Safely extract text for pattern matching
            if "Match" in last_ai_text:
                with st.expander("📄 View Extracted Verification Report", expanded=st.session_state.graph_paused):
                    st.markdown(last_ai_text)

        # C. Interrupted Verification Gate
        if st.session_state.graph_paused:
            st.warning("🚨 **Human Intervention Gate:** Approve data alignment scores below to build artifact.")
            gc1, gc2 = st.columns(2)
            with gc1:
                if st.button("✅ Approve & Engineer Asset", type="primary", use_container_width=True, key="approve-button"):
                    with st.spinner("Processing handover... Building cover letter..."):
                        for event in career_agent.stream(None, st.session_state.config, stream_mode="values"):
                            pass
                        st.session_state.graph_paused = False
                        st.rerun()
            with gc2:
                if st.button("❌ Disapprove & Reject", type="secondary", use_container_width=True, on_click=clear_workspace, key="disapprover-button"):
                    with st.spinner("Misalingment between candidate skills and needed skills for the Job. Human dissapproved asset generation !!! \n Clearing Workspace"):
                        pass
 
        # D. Finish Artifact Output with Copy option and Iterative Feedback Loops
        if not st.session_state.graph_paused and graph_messages:
            # Re-read trailing message out of state
            latest_msg = graph_messages[-1]
            print("LAST MESSAGE FROM THE GRAPH AFTER ASSET IS ENGINEERED", latest_msg)

            # print(f" MESSAGE FROM THE GRAPHE BEFORE THE COVER LETTER IS ENGINEERED:\n {latest_msg}")

            latest_msg_text_content = extract_text_content(latest_msg.content)
            
            if isinstance(latest_msg, AIMessage) and not latest_msg.tool_calls and "Technical Match" not in latest_msg_text_content:
                st.success("🎉 Tailored Cover Letter Successfully Engineered!")
                
                # Render clean copyable text layout using standard markdown blocks
                st.markdown("### Generated Asset Draft")
                st.code(latest_msg_text_content, language="markdown") # Streamlit gives standard .code segments an instant hover 'Copy' button out of the box!

                # Automated LLM-as-a-Judge Evaluation Suite
                st.markdown("---")
                st.subheader("🧪 Automated Evals & Quality Control")
                st.caption("Run LLM-as-a-Judge to grade Faithfulness, Skill Coverage, and Tone before finalizing.")
                if st.button("🔍 Run Automated Quality & Factuality Eval", use_container_width=True, key="evaluator_button"):
                    with st.spinner("Evaluating asset against vector evidence with LLM Judge..."):
                        # Aggregate tool results for evidence text
                        evidence_texts = [
                            extract_text_content(message.content) 
                            for message in graph_messages 
                            if isinstance(message, ToolMessage) or "Verified Resume" in extract_text_content(message.content)
                        ]
                        combined_evidence = "\n".join(evidence_texts)
                        print("Extracted combined Evidences: \n", combined_evidence)
        

                        # Initialize the evaluator agent 
                        evaluator = AgentEvaluator()
                        st.session_state.eval_report = evaluator.evaluate_asset(
                            job_description=job_post,
                            resume_evidence=combined_evidence,
                            generated_asset=latest_msg_text_content
                        )
                # Display Eval Report results if available
                if st.session_state.eval_report:
                    report = st.session_state.eval_report
                    # report  = rep[0]
                    # metrics = rep[1]
                    # Verdict Banner
                    if "PASSED" in report.overall_verdict:
                        st.success(f"🟢 **Verdict:** {report.overall_verdict}")
                    elif "WARNING" in report.overall_verdict or "REVISION" in report.overall_verdict:
                        st.warning(f"🟡 **Verdict:** {report.overall_verdict}")
                    else:
                        st.error(f"🔴 **Verdict:** {report.overall_verdict}")
                    # Score Metrics
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Faithfulness Score", f"{int(report.__getattribute__("faithfulness_score") * 100)}%")
                    e2.metric("Skill Coverage", f"{int(report.__getattribute__("skill_coverage_score") * 100)}%")
                    e3.metric("Tone Quality", f"{int(report.__getattribute__("tone_quality_score")* 100)}%")

                    with st.expander("📝 View Detailed Judge Critique & Hallucination Check", expanded=True):
                        st.markdown(f"**Reasoning:** {report.judge_reasoning}")
                        if report.hallucinated_claims:
                            st.markdown("**⚠️ Unverified/Hallucinated Claims Detected:**")
                            for claim in report.hallucinated_claims:
                                st.markdown(f"- `{claim}`")
                        else:
                            st.markdown("✅ **Zero hallucinations detected.** All claims are grounded in vector evidence.")




                # ---- FOURTH UPGRADE: REVISION FEEDBACK LOOP ----  
                st.markdown("---")
                st.subheader("💬 Refine Asset via Live Chat")
                st.caption("Tell the agent what adjustments you want (e.g., 'Make it tone down the technical jargon' or 'Translate it to French').")

                    
                # Render previous conversational changes if they exist
                for past_msg in graph_messages:
                    past_msg_text_content = extract_text_content(past_msg.content)
                    if isinstance(past_msg, HumanMessage) and "Analyze this job" not in past_msg_text_content:
                        st.chat_message("user").write(past_msg_text_content)
                    elif isinstance(past_msg, AIMessage) and "Technical Match" not in past_msg_text_content and past_msg != latest_msg:
                        # Only show older chat revisions
                        if len(past_msg_text_content) < 1500: # Chat response text
                            st.chat_message("assistant").code(past_msg_text_content, language="markdown")

             
                # Feed entry input fields
                feedback = st.chat_input("Ask for changes here...", key=f"chat_feedback_input_{st.session_state.session_index}")
                
                if feedback:
                    # Append user feedback message structure directly to the frozen thread state
                    with st.spinner("Re-engineering asset structure with changes..."):
                        career_agent.update_state(st.session_state.config, {"messages": [HumanMessage(content=feedback)]})
                        
                        # Resume graph execution specifically into the chat refinement node
                        for event in career_agent.stream(None, st.session_state.config, stream_mode="values"):
                            pass
                        st.rerun()
    else:
        st.info("✨ Systems idle. Upload credentials and paste job descriptions to start the engine loops.")
