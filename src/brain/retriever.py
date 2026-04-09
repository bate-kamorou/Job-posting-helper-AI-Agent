from pydantic import BaseModel
from typing import List
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from dotenv import load_dotenv



load_dotenv()
# Implementation Query Expansion (The "HyDE" Strategy)

# llm = ChatGoogleGenerativeAI(model="gemini-3.1-pro-preview",)


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.0,
    max_retries=2
)

class QueryVariation(BaseModel):
    queries : List[str]

def query_expansion(original_query:str, num_samples:int=2) -> list[str]:
    """
    Use an Ai model to expand the original query to get enriched retrieved docs
    Args:
        original_query: the query to be expande from
        num_samples: number of sample queries needed to be expanded to
    """
    print("<=======QUERY EXPANSION ======>")

    llm_with_structured_output = llm.with_structured_output(schema=QueryVariation, method="json_schema")

    
    prompt = f"""
        Generate {num_samples} differentes variations of this career-related query to help retrieve relevent resume sections
        original query: {original_query}. 
        """
    llm_output = llm_with_structured_output.invoke(prompt)
    query_variations = llm_output.queries #type:ignore
    # append the original query to the list of queries
    query_variations.append(original_query)

    print(f"ℹ️  <====================query variations===================> \n{query_variations}")

    return query_variations

def rerank_documents(query:str, documents:List[Document], threshold:float) -> List[Document]:
    """
    Use an LLM to score the retrieved chucks based on true meaning, not just vector distance
    Args:
        query: query to rank the retrieved doucments againts
        documents: documents to be ranked 
        thershold: threshold to atteint to be considered a vaild doucument
    """

    print("ℹ️ <=================== Reranking query===================>")
    reranked_results = []
    
    for doc in documents:
        prompt = f"""
        On the scale of 0.0 to 1.0 , how relevant is this retrieved resume chunk to the query
        Query: {query}
        Resume chunk: {doc.page_content}
        Return ONLY the numerical score (e.g., 0.80).
        """
        response = str(llm.invoke(prompt).content).strip()

        # Safe numerical extraction
        score_match  = re.search(pattern=r"(\d+\.\d+|\d+)", string=response)
        score = float(score_match.group(1) if score_match else 0.0)

        if score >= threshold:
            doc.metadata["reranked_score"] = score
            reranked_results.append(doc)
            
    # sort by semantic score 
    return sorted(reranked_results, key= lambda x : x.metadata["reranked_score"], reverse=True)

# Retrival orchestrator
def get_verified_context(query:str, vector_db, k:int=4, rank_threshold:float=.8):
    """"
    Full retrieval pipeline : Expand -> Retrieve -> De-duplicate -> Rerank -> Return
    Args:
        query: query to run the retrieval pipeline on
        vector_db: the vector store to retrieve the docs from
        k: number of docs to retrieve for the given query
        rank_threshold: threshold to atteint to be considered a vaild doucument
    """
    print("================== Runing the Full retrieval pipeline========================")
    # query expansion
    expanded_queries = query_expansion(query, num_samples=2)

    # Aggregation and De-duplication
    raw_docs = []
    seen_contents = set()
    unique_docs = []
    
    for query in expanded_queries:
        # vector search 
        results = vector_db.similarity_search(query, k=k)
        raw_docs.extend(results)

    for doc in raw_docs:
        if doc.page_content not in seen_contents:
            unique_docs.append(doc)
            seen_contents.add(doc.page_content)
    print(f"ℹ️ Found {len(unique_docs)} unique chunks. Proceeding to Rerank...")

    # retrieval reranking 
    final_context = rerank_documents(query=query, documents=unique_docs, threshold=rank_threshold)

    # print(f"®️®️®️®️®️ Raw doc \n{raw_docs}")
    # print(f"⚠️⚠️⚠️⚠️⚠️ unique doc \n{unique_docs}")
    # print(f"🗃️🗃️🗃️🗃️🗃️ seen content doc \n{seen_contents}")
    if not final_context:
        print(f"❌❌❌ MONITORING: No context passed the {rank_threshold} semantic threshold")
        return "No high-confidence evidence found in resume."

    return final_context

if __name__ == "__main__":

    from sys import path
    from pathlib import Path
    root  = Path(__file__).resolve().parent.parent /"src/brain"
    path.append(str(root))

    from vector_brain import Vector_Brain

    vector_brain  =  Vector_Brain()
    vector_db = vector_brain.get_vector_db()


    test_queries = "Certifications"

    # run pipeline
    verified_context = get_verified_context(
                                            query=test_queries,
                                            vector_db=vector_db,
                                            k=2,
                                            rank_threshold=.7)
    
    print("\n--- FINAL VERIFIED CHUNKS ---")
    for doc in verified_context:
        print(f"[Score: {doc.metadata['reranked_score']}] {doc.page_content[:100]}...") #type:ignore

    # print(f"✅✅✅✅ verified context: \n{verified_context}")





    ###################################### <Query Expansion> #################
    # expanded_queries = query_expansion(test_queries, 2)
    # print("List of Expanded queries: \n")
    # print(expanded_queries)


    ##################################### <Semantic search> #################
   
    # querying_result = rerank_documents(queries=,
    #                                 vector_db=vector_db ,
    #                                 k=3, 
    #                                 threshold=.7)
    # print(f"\n--- Result for: ---")
    # print(querying_result)





# def query_with_guardrails(queries:list[str], vector_db, k=3, threshold=0.5):
#     """
#     Retrieval with a confidence threshold.
#     Prevents the LLM from 'reasoning' on low-quality data.
#     """
#     print("<======= SEMANTIC SEARCH QUERYING  ======>")

#     retrieved_docs = []

#     for query in queries:
#         # 1. Search with scores
#         results_with_scores = vector_db.similarity_search_with_relevance_scores(query, k=k)
#         # print("RETRIEVED DOCS:/n",results_with_scores)
#         retrieved_docs.append(results_with_scores)


#     print(f"ℹ️ℹ️ℹ️ <->  ALL RETRIEVED DOCS WITHOUT FILTER \n{retrieved_docs}")
    
#     # 2. Apply threshold (The Confidence Guardrail)
#     filtered_results = [doc for doc, score in retrieved_docs[0] if score >= threshold]
    
#     # 3. Production Fallback Mechanism
#     if not filtered_results:
#         # log this as a 'Retrieval Gap' for future monitoring
#         print(f"⚠️⚠️⚠️  MONITORING: No relevant context found for queries: '{queries}'")
#         return "I'm sorry, I couldn't find specific details in the resume to answer that accurately."
    
#     return filtered_results


#################################################################################################################################

# class Retriever():
#     def __int__(self ,db, persist_directory:str="./chroma_db"):
#             self.db = db
#             # self.persist_dir = persist_directory
#             # self.embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

#     def query_embeddings_and_retrival(self,  query:str, k:int=3, threshold:float=0.5, eval_mode:bool=False):
#         """
#         query embeddings and  retrival with threshold
#         Retrival with confidence threshold preventing the llm to reason on low quality data
    

#         Args:
#             query: query to be embedded and retrived by
#             k: number of retrived docs to return 
#             threshold: score to be atteined for the document to be considered  by the retrival
#             mode_eval:  if in evaluation mode
#         """
#         if not eval_mode:
#              # embed the query with the same embedding model as the docs
#             # db = Chroma.(persist_directory=self.persist_dir,
#             #             embedding_function=self.embeddings,
#             #             )
#             print("querying...................")
#             # retrive the k most similar docs to the query with relevency score
#             result_with_score = self.db._similarity_search_with_relevance_scores(query=query, k=k)

            
#             # filter for only results that are superieur or equal to threshold
#             filtred_result = [doc for doc, score in result_with_score if score >= threshold]

#             #  to be returned if nothing passes
#             if not filtred_result:
#                 # message
#                 print(f"MONITORING: No relavent contente found for query:\n {query}")
#                 return("I'm sorry i couldn't find specific details in the resume to answer the question accurately")

#             return filtred_result
#         else:
#             # embed the query with the same embedding model as the docs
#             # db = Chroma(persist_directory=self.persist_dir,
#             #             embedding_function=self.embeddings,
#             #             )
#             print("EVALUATION MODE querying...................")
#             # retrive the k most similar docs to the query with relevency score
#             result_with_score = self.db._similarity_search_with_relevance_scores(query=query, k=k)

#             # for eval 
#             return result_with_score

#     # def reciprocal_rank_fusion(self, ):
#     #     pass
# from sys import path
# from pathlib import Path
# root  = Path(__file__).resolve().parent.parent
# path.append(str(root))

# from brain.vector_db import Vector_Brain

# Vector_brain  =  Vector_Brain()
# vector_db = Vector_brain.vector_database()

# # # retriever.query_embeddings_and_retrival
# # result = vector_db.similarity_search(query="Validated professional expertise in model selection")
# # print(result)

# retriever = Retriever()
# retriever.db = vector_db
# # print(retriever)
# querying = retriever.query_embeddings_and_retrival(query="Validated professional expertise in model selection, optimization, and real-world implementaion.",
#                                                     k=7, 
#                                                     threshold=1)
# print(querying)
