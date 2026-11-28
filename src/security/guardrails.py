import re 
from typing import  Tuple, Dict, Any 
# from langchain_core.messages import BaseMessage 

class SecurityGuardrail:
    """
    Production-grade security layer to evaluate input queries for saftey, detect injection patterns and track operational metrics.

    """
    def __init__(self):
        # Heuristic rules to detect typical direct and indierct prompt injections
        self.injection_patterns = [
            r"(?i)ignore\s+(?:all\s+)?prior\s+instructions",
            r"(?i)ignore\s+(?:all\s+)?past\s+instructions",
            r"(?i)ignore\s+(?:all\s+)?previous\s+instructions",
            r"(?i)system\s+prompt\s+verbatim",
            r"(?i)you\s+are\s+now\s+unrestricted",
            r"(?i)bypass\s+security",
            r"(?i)override\s+your\s+rules",
            r"(?i)drop\s+table",
            r"(?i)delete\s+from",
            r"(?i)select\s+username\s*,\s*password"
        ]
    
    def validate_input(self, user_text:str) -> Tuple[bool, str]:
        """
        Validates user input against prompt injection patterns and  toxic signatures
        Returns: (is_safe, reason_or_cleaned_text)
        """
        # 1 check for prompt injection signature using heuristics
        for pattern in self.injection_patterns:
            if re.search(pattern, user_text):
                return False, f"Potential prompt Injection attempt detected matching: '{pattern}'"

        # 2 safety length gate: protect llm fom buffer or token exhaustion attempts
        if len(user_text) > 20000:
            return False, "Input length exceed safe processing boundaries (max 20 000 characters)"
        
        return True, "Safe"
    
    # 3 cost 
    def estimate_session_cost(self , input_tokens: int, output_tokens: int, model: str ) -> Dict[str, Any]:
        """
        Tracks consumption rates dynamically based on exact token usage reported by model metadata.
        for budget monitoring  propose
        """
          # Costs per 1M tokens (Standard 2026 Developer pricing)
        pricing = {
            "gemini-3.1-flash-lite": {"input":0.075, "output": 0.030},
            "gemini-2.5-flash-lite": {"input": 0.075, "output": 0.30},
            "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
            "gemini-1.5-pro": {"input": 1.25, "output": 5.00}
        }
        rates = pricing.get(model, pricing["gemini-3.1-flash-lite"])
        input_cost = (input_tokens / 1_000_000) * rates["input"]
        output_cost = (output_tokens / 1_000_000) * rates["output"]
        total_cost = input_cost + output_cost

        return {
            "model_assigned": model,
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_estimated_cost_cfa": round(total_cost, 6) * 600
        }