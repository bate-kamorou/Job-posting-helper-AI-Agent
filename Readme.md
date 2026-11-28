# 🤖 Autonomous Career Architect AI Engine

An end-to-end, production-grade Multi-Agent AI Application that analyzes target job postings, verifies candidate credentials using semantic vector retrieval, visualizes skill alignment, and drafts human-like cover letters with real-time cost telemetry and automated quality evaluation.

## 🏗️ System Architecture

The system is built as a cyclic, state-persisted LangGraph workflow engineered with strict security boundaries, human-in-the-loop checkpoints, and modular agent skills:

                      [User Uploads PDF CV + Job Post]
                                      │
                                      ▼
                       ┌─────────────────────────────┐
                       │    🛡️ Guardrail Node        │
                       │ (Prompt Injection & Length) │
                       └──────────────┬──────────────┘
                                      │
                        ┌─────────────┴─────────────┐
                        │                           │
                     [Unsafe]                    [Safe]
                        │                           │
                        ▼                           ▼
                 [Halt & Alert]       ┌──────────────────────────┐
                                      │  🧠 Orchestrator Node    │
                                      │(Skill Extraction & Plan) │
                                      └────────────┬─────────────┘
                                                   │
                      ┌────────────────────────────┘  
                      |                                          
                [⚒️ Calls Tool]
                (Search Resume)               
                      │                           
                      ▼                          
       ┌─────────────────────────────┐              ┌───────────────────┐
       │ 🔍 RAG & Reranker Tool     │               │ 🛑 Human Gate    │
       │ (Query Expansion + Judge)   │      ──►     │  (Approval UI)    │
       └─────────────────────────────┘              └─────────┬─────────┘
                                                ┌─────────────┴─────────────┐
                                         [Human Approved]            [Human Rejected]
                                                │                         │
                                                ▼                         ▼
                                     ┌───────────────────┐       ┌───────────────────┐ 
                                     │ ✍️ Drafter Node   │       │ 🙅 End Run  &    │
                                     │ & Humanizer       │       │  Clear workspace  │
                                     └─────────┬─────────┘       └───────────────────┘
                                               │             
                                               │             
                                               ▼ 
                                ┌─────────────────────────────┐
                                │ 🕵️ Evaluator & juge Node    │
                                │       ( LLM Judge)          │
                                └──────────────┬──────────────┘
                                 ┌─────────────┴─────────────┐
                                 ▼                           ▼
                          [👎Low Score]               [👍High Score] 
                                 │                           │
                                 ▼                           ▼ 
                       ┌───────────────────┐        ┌───────────────────┐
                       │ 💬 Chatter Node   │        │ ✅ Cover letter  │
                       │ (Live Refinement) │        │ Ready for use     │
                       └───────────────────┘        └───────────────────┘        

### ✨ Key Production Features

Multi-Tenant Dynamic Vector Brain (src/brain/vector_brain.py): Parses in-memory PDF resume streams (PyMuPDF), normalizes text, and isolates ChromaDB vector collections per user session via RunnableConfig injection.

Query Expansion & Semantic Reranking (src/brain/retriever.py): Expands extracted job requirements into multi-query variations and utilizes an LLM Judge to score and filter retrieved resume chunks against strict confidence thresholds.

Defense-in-Depth Security Guardrails (src/security/guardrails.py): Intercepts incoming job postings and chat inputs to detect prompt injection signatures, SQL exploits, and payload anomalies prior to model execution.

Human-in-the-Loop (HITL) State Gates: Leverages SQLite checkpointers (SqliteSaver) to pause graph execution after skill verification, rendering a live Matplotlib alignment matrix for user approval before asset generation.

Modular "Humanizer" Agent Skill (src/agent/skills/humanizer.md): Dynamically injects stylistic negative constraints into the drafter and revision nodes to eliminate robotic AI tropes, rule-of-three lists, and corporate filler.

Automated LLM-as-a-Judge Evals (src/evals/evaluator.py): Evaluates generated cover letters on Faithfulness (anti-hallucination), Skill Coverage, and Tone Quality using structured Pydantic schemas.

Real-Time Cost & Token Telemetry (app.py): Tracks exact prompt and output token usage across all in-graph and out-of-graph LLM calls, displaying cumulative USD session costs live in the UI.

### 📁 Project Structure

       ```bash
       Job-posting-helper-AI-Agent/
       ├── app.py                          # Main Streamlit UI, visualizations, telemetry & chat loop
       ├── career_architect.db             # SQLite persistence database for LangGraph checkpoints
       ├── .env                            # API keys and LangSmith tracing configuration
       ├── requirements.txt             # Project dependencies
       └── src/
       ├── agent/
       │   ├── orchestration.py        # LangGraph workflow, nodes, edges & RunnableConfig tools
       │   └── skills/
       │       └── humanizer.md        # Modular agent skill instructions for natural writing
       ├── brain/
       │   ├── retriever.py            # Query expansion and LLM semantic reranking validator
       │   └── vector_brain.py         # PDF text extraction, cleaning & session ChromaDB builder
       ├── evals/
       │   └── evaluator.py            # Automated LLM-as-a-Judge quality & factuality suite
       └── security/
              └── guardrails.py        # Prompt injection filters & token cost estimator
       ```

### 🛠️ Tech Stack

Agentic Orchestration: LangGraph, LangChain Core

LLMs & Embeddings: Google Gemini (gemini-2.5-flash-lite, gemini-2.5-flash, gemini-embedding-001)

Vector Database: ChromaDB (Session-isolated persistence)

Frontend & Visualization: Streamlit, Pandas, Matplotlib

Document Processing: PyMuPDF (fitz), BeautifulSoup4

Data Validation & Persistence: Pydantic v2, SQLite3

Observability: LangSmith Tracing (LANGCHAIN_TRACING_V2)

🚀 Getting Started

1. Clone the Repository

       ```bash
       git clone https://github.com/kamoroubate/job-search-ai-agent.git
       cd job-search-ai-agent
       ```

2. Create Virtual Environment & Install Dependencies

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
3. Configure Environment Variables

Create a .env file in the root directory and add your API keys:

GOOGLE_API_KEY="your_google_gemini_api_key"

### Optional: Enable LangSmith Production Observability

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY="your_langsmith_api_key"
LANGCHAIN_PROJECT="career-architect-production"
4. Launch the Application

streamlit run app.py

#### 📊 Workflow Walkthrough

Upload Resume: Upload any PDF CV in the left sidebar. The Vector Brain extracts, cleans, chunks, and indexes the document into a unique session directory.

Analyze Job Description: Paste a target job posting (English, French,  ...) and execute the pipeline. The Guardrail Node validates the input before the Orchestrator extracts requirements and queries your resume.

Review Alignment Matrix: Inspect the generated confidence bar chart and technical verification report. Click Approve & Engineer Asset to proceed.

Evaluate & Refine: Copy the generated cover letter, run the Automated Quality & Factuality Eval to verify zero hallucinations, or use the Live Chat to iterate on tone, length, or language.
