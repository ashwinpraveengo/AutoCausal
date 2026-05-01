"""
LLM Integration Module for AutoCausal-CAN
Provides Gemini-based fault explanation and reasoning
"""

from .gemini_client import initialize_gemini, generate_response
from .explanation import explain_fault

__all__ = ["initialize_gemini", "generate_response", "explain_fault"]
