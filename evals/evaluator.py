
from typing  import List
from pydantic import BaseModel , Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# from _collections_abc  import Mapping
# from typing import Any

class EvaluationReport(BaseModel):
    faithfulness_score: float = Field(
        description="Score between 0.0 and 1.0 indicating if all claims are strictly grounded in the candidate's resume evidence."
    )
    skill_coverage_score: float = Field(
        description="Score between 0.0 and 1.0 evaluating how comprehensively target job skills were matched."
        )
    tone_quality_score: float = Field(
        description="Score between 0.0 and 1.0 assessing professional, enginnering-focused tone and conciseness"
    )
    hallucinated_claims: List[str] = Field(
        default_factory=list,
        description="List of any unverified skills or unsupported claims found in the generated asset." 
        )
    overall_verdict: str = Field(
        description="Final status decision: 'PASSED (PRODUCTION READY)', 'NEEDS REVISION','FAILED (HALLUCINATION DETECTED)'."
    )
    judge_reasoning: str = Field(
        description="Detailed analytical critique explaining the scores and identifying areas of improvement."
    )
    

class AgentEvaluator:
    """
    Automated evaluation pipeline operating as an 'LLM-as-a-Judge'.
    Performs tri-axis evaluations on generated career assets:
    1. Faithfulness & Groundedness (Anti-hallucination check)
    2. Requirement Coverage (Recall against job requirements)
    3. Tone & Writing Quality (Precision and professional formatting)
    4. overall veridict of the eval (Passed , Failed or Revision)
    """
    def __init__(self, model_name:str="gemini-2.5-flash"):
        self.judge_llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.0,
        ).with_structured_output(EvaluationReport)

    def evaluate_asset(
            self,
            job_description:str,
            resume_evidence:str,
            generated_asset:str,
    ) -> EvaluationReport:
        """
        Run comprehensive evaluation on the asset against retrieved evidence and job context
        """
        system_instructions = (
            "You are an impartial Senior AI Auditor and Technical Career Coach. "
            "Your job is to rigorously evaluate generated job application content against raw candidate evidence and target position announcements."
            "Check strictly for factual correctness, lack of hallucinations and tone quality."
        )

        user_prompt = f"""
        ### EVALUATION TASK
        Analyze the generated cover letter against the provided candidate resume evidence and job requirements.
        
        ### 1. TARGET JOB DESCRIPTION:
        {job_description}

        ### 2. VERIFIED RESUME EVIDENCE:
        {resume_evidence if resume_evidence else 'No explicit matche provided.'}

        ### 3. GENERATED COVER LETTER / ASSET:
        {generated_asset}

        ### EVALUATION INSTRUCTIONS:
        - **Faithfulness (0.0 - 1.0)**: Verify if EVERY claim in the draft is backed by evidence. Deduct heavily for fabricated titles, dates, or unproven technical skills.
        - **Skill Coverage (0.0 - 1.0)**: Determine how effectively key requirements from the job post were addressed.
        - **Tone Quality (0.0 - 1.0)**: Rate clarity, conciseness, and professional tone.
        - **Hallucinations**: List specific lines/skills that lack evidence.
        - **Verdict**: Assign 'PASSED (PRODUCTION READY)' if Faithfulness >= 0.8, else if  Faithfulness <= 0.8  and >= 0.5 'NEEDS REVISION' else 'FAILED (HALLUCINATION DETECTED)'.
        """

        try:
            llm_judge_response = self.judge_llm.invoke([
                SystemMessage(content=system_instructions),
                HumanMessage(content=user_prompt)
            ])

            if isinstance(llm_judge_response, EvaluationReport):
                
                 return llm_judge_response
            else:
                return  EvaluationReport(
                    faithfulness_score=0.0,
                    skill_coverage_score=0.0,
                    tone_quality_score=0.0,
                    hallucinated_claims=[],
                    overall_verdict="None", 
                    judge_reasoning="LLM JUDGE FAILED TO RESPOND IN RIGHT FORMAT"
                )

            # if isinstance(llm_judge_response, Mapping):
            #    report =  llm_judge_response.get("parsed")
            #    print("\n REPORT : \n", report)
            #    raw_message : Any  = llm_judge_response.get("raw")
            #    print("\n RAW_MESSAGE : \n", raw_message)


            # # print("n LLM JUDGE RESPONSE \n :", llm_judge_response) 
            # # # report =  (llm_judge_response if isinstance(llm_judge_response, EvaluationReport) else llm_judge_response)
            # # print("\n REPORT : \n", report)
            # # # raw_message = llm_judge_response.get("raw")
            # # print("\n RAW_MESSAGE : \n", raw_message)
            # # extract exacte usage metadata directly from raw llm judge response
            # usage_data = {"input_tokens":0, "output_tokens": 0}
                
            # if raw_message :
            #     usage_metadata = getattr(raw_message, "usage_metadata", None)
            #     print("\n USAGE_METADATA : \n", usage_metadata)
            #     if isinstance(usage_metadata, dict):
            #         usage_data["input_tokens"] = usage_metadata.get("input_tokens", 0)
            #         usage_data["output_tokens"] = usage_metadata.get("input_tokens", 0)
            # else :
            #         response_metadata = getattr(raw_message, "response_metadata", None)
            #         if isinstance(response_metadata, dict):
            #             token_usage = response_metadata.get("usage_metadata") or response_metadata.get("usage") or {}
            #             if isinstance(token_usage, dict):
            #                 usage_data["input_tokens"] = token_usage.get("input_tokens", token_usage.get("prompt_tokens", 0))
            #                 usage_data["output_tokens"] = token_usage.get("output_tokens", token_usage.get("completion_tokens", 0))
            # print("\n TOKEN USAGE METADATA : \n", usage_data)


            # if isinstance(report, EvaluationReport):
            #     return report, usage_data
                
            # if report is None:
            #     report =  EvaluationReport(
            #         faithfulness_score=0.0,
            #         skill_coverage_score=0.0,
            #         tone_quality_score=0.0,
            #         hallucinated_claims=[],
            #         overall_verdict="NEEDS REVISION", 
            #         judge_reasoning="Evaluation report returned None"
            #     )
            #     return report , usage_data
            
        except Exception as e:
            print(f"⚠️ Evaluation pipeline exception:\n {e}")
            failed_report =  EvaluationReport(
                faithfulness_score=0.0,
                skill_coverage_score=0.0,
                tone_quality_score=0.0,
                hallucinated_claims=[f"Evaluation failed: {str(e)}"],
                overall_verdict="FAILED",
                judge_reasoning="Failed to execute evaluation judge LLM call."
            )
            return failed_report

        

