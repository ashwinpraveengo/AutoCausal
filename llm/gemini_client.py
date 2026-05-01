"""
Gemini LLM Client for AutoCausal-CAN (UPDATED SDK)
Production-ready version using google-genai
"""

import os
from dotenv import load_dotenv
from google import genai


# Load environment variables
load_dotenv()

# Global client
_client = None


def initialize_gemini():
    """
    Initialize Gemini API
    
    Returns:
        bool: True if initialized, False otherwise
    """
    global _client

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print("⚠️ GEMINI_API_KEY not found in .env")
        return False

    try:
        _client = genai.Client(api_key=api_key)
        print("✅ Gemini initialized (new SDK)")
        return True
    except Exception as e:
        print(f"❌ Gemini init failed: {e}")
        return False


def generate_response(prompt):
    """
    Generate response using Gemini
    
    Args:
        prompt (str)
    
    Returns:
        str
    """
    global _client

    if _client is None:
        return "[LLM not initialized]"

    try:
        response = _client.models.generate_content(
            model="gemini-flash-latest", 
            contents=prompt
        )

        return response.text

    except Exception as e:
        return f"[LLM Error: {str(e)}]"


def generate_response_with_safety(prompt):
    """
    Safe wrapper
    """
    try:
        return generate_response(prompt)
    except Exception as e:
        return (
            "[AI Explanation unavailable]\n\n"
            f"Error: {str(e)}"
        )