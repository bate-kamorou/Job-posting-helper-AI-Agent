
from langchain_google_genai import  GoogleGenerativeAI

from dotenv import load_dotenv
load_dotenv()

# Evaluation of the retrieval 
class Retrieval_Eval:
    """
    Evalution of the retrieval against a golden test set 
    Args:
        retriever: retrieval engine to evaluate

    Method:
        exact_keyword_match_eval: Run the evaluation of the retrieval on the golden test set
    """
    def __init__(self, retriever) -> None:
        self.retriever = retriever
        self.model = GoogleGenerativeAI(model="gemini-2.5-flash-lite")

    # exact keywords matche evaluation 
    def exact_keyword_match_eval(self,test_cases:list[dict],threshold:float, k=3):
        """
        Run the evaluation of the retrieval on the golden test set
        Args:
            test_cases:  Golden set to run the eval on 
            threshold: relevency score to atteint to be consider by the retrieval engine
            k: number of samples to consider
        """
        
        print(f"--- Starting retrieval Evaluation with Threshold of {threshold} and {k} samples  ---")
        match = 0
      
        for case in test_cases:
            # perform search with Score
            result = self.retriever.similarity_search_with_relevance_scores(case["query"], k=k)
            print("-"* 50)
            # filter for threshold
            valid_chunks = [[doc ,score] for doc, score in result if score >= threshold]
            print(valid_chunks)

            # check for "match" (does the correct context exist in the retrived doc)
            is_match = any(case["expected_keyword"].lower() in doc.page_content.lower() for doc, score in valid_chunks)

            if is_match:
                match += 1
                # find the highest score
                best_score = [score for doc, score in valid_chunks if case["expected_keyword"].lower() in doc.page_content.lower()]
                print(f"✅✅✅ PASS | Query: '{case["query"]}' | Best Score: {max(best_score)if best_score else best_score} ")
            else:
                bad_scoring = [score for doc, score in valid_chunks if case["expected_keyword"].lower() not in doc.page_content.lower() ]
                print(f"❌❌❌ FAIL | Query '{case["query"]} with a High score of :{max(bad_scoring) if bad_scoring else bad_scoring} | Reason: Context not found in retrieved chunk")
                print("Top chunks retrived : \n" , [doc.page_content for doc, score in valid_chunks if case["expected_keyword"].lower() not in doc.page_content.lower()])
               
            

        # Calculate Final Metrics
        match_rate = (match / len(test_cases)) * 100
        print(f"\n---- Finale Results ----")
        print(f"Overall Match Rate: {match_rate:.2f}%")
        return f"{match_rate:.2f}%"
    
    # implementing an LLm as a judge
    def llm_judge_eval(self, query, context):
        
        # context = self.retriever.similarity_search_with_relevance_scores(query, k=k)
        # print("-"* 50)
        # filter for threshold
        # valid_context = [[doc ,score] for doc, score in context if score >= threshold]
        
        llm_judge_prompt = f"""
        You are an expert recruiter. 
        Query: {query}
        Retrieved Context: {context}
        
        Does the Context contain evidence that the candidate has the skill mentioned in the Query?
        Answer with 'YES' or 'NO'.
        if 'NO' tell why, max 50 words 
        
        """
        llm_response = self.model.invoke(llm_judge_prompt)
        # print("<---llm response--->",llm_response)
        return llm_response


        
    


test_cases = [
           {
                "query": "What did bate build?",
                "expected_keyword": "building end-to-end AI pipelines and predictive analytics",
            },  
            {
                "query": "Is Bate certified by IBM?",
                "expected_keyword": "Machine Learning Specialist",
            },
            {
                "query": "what are bate TECHNICAL SKILLS ?",
                "expected_keyword": "NLP Specialization",
            },
            {
                "query": "AI Enterprise Workflow",
                "expected_keyword": "End-to-End Creation and Deployment",
            },
          
            
        ]

if __name__ == "__main__":

    from sys import path
    from pathlib import Path
    root  = Path(__file__).resolve().parent.parent 
    path.append(str(root))
    from src.brain.vector_brain import Vector_Brain 

    vector_brain  =  Vector_Brain(persist_directory="./chroma_db_2")
    vector_db = vector_brain.get_vector_db()

    retrival_eval = Retrieval_Eval(vector_db)



    # for case in test_cases:
    #     run_eval = retrival_eval.llm_judge_eval(query=case["query"], k=3, threshold=.6)
    #     # print(run_eval)
    #     if "YES" in run_eval:
    #         print(f"Context retrieved for query {case['query']} is valid ✅✅✅")
    #     else:
    #         print(f"Context retrieved for query {case['query']} is not valid ❌❌❌ REASON: {run_eval}")

