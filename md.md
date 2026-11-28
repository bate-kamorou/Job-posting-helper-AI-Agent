# 🏗️ System Architecture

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
                 [Halt & Alert]       ┌───────────────────────────┐
                                      │  🧠 Orchestrator Node     │
                                      │ (Skill Extraction & Plan) │
                                      └────────────┬─────────────┘
                                                   │
                      ┌────────────────────────────|  ───┐
                      |                                          
                [⚒️ Calls Tool]
                (Search Resume)               
                      │                           
                      ▼                          
       ┌─────────────────────────────┐                   ┌───────────────────┐
       │ 🔍 RAG & Reranker Tool     │                    │ 🛑 Human Gate    │
       │ (Query Expansion + Judge)   │      ──►          │ (Approval UI)     │
       └──────────────┬──────────────┘                   └─────────┬─────────┘
                                      │                            │
                                      │                     [Assessment Ready]
                                                                   │
                                      └──────────────┐             ▼
                                                     │   ┌───────────────────┐
                                                     │   │ ✍️ Drafter Node   │
                                                     │   │ (+ Humanizer.md)  │
                                                     │   └─────────┬─────────┘
                                                     │             │
                                                     │             ▼
                                                     │   ┌───────────────────┐
                                                     │   │ 💬 Chatter Node   │
                                                     └──►│ (Live Refinement) │
                                                         └───────────────────┘
