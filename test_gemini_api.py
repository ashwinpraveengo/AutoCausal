#!/usr/bin/env python3
"""
Quick diagnostic script for Gemini API configuration
"""

import os
import sys
from dotenv import load_dotenv

print("=" * 60)
print("🔍 Gemini API Diagnostic Test")
print("=" * 60)

# Load environment
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY", "")

# Check if key exists
print("\n1️⃣ Checking API key...")
if not api_key:
    print("   ❌ GEMINI_API_KEY not found in .env")
    print("\n   Fix: Create .env file with:")
    print("   GEMINI_API_KEY=your_key_from_https://makersuite.google.com/app/apikeys")
    sys.exit(1)

if api_key == "your_api_key_here":
    print("   ❌ GEMINI_API_KEY is still the placeholder")
    print("\n   Fix: Replace with actual key from:")
    print("   https://makersuite.google.com/app/apikeys")
    sys.exit(1)

print(f"   ✅ API key found: {api_key[:10]}...{api_key[-5:]}")

# Try to import and configure
print("\n2️⃣ Configuring Gemini...")
try:
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    print("   ✅ Configuration successful")
except Exception as e:
    print(f"   ❌ Configuration failed: {e}")
    sys.exit(1)

# Test models
print("\n3️⃣ Testing available models...")
models_to_test = [
    'gemini-pro',
    'gemini-1.5-flash',
    'gemini-2.0-flash',
]

working_model = None
for model_name in models_to_test:
    try:
        print(f"   Testing {model_name}...", end=" ")
        model = genai.GenerativeModel(model_name)
        response = model.generate_content("Say 'OK'")
        if response and response.text:
            print(f"✅ Works!")
            working_model = model_name
            break
        else:
            print("❌ No response")
    except Exception as e:
        err_msg = str(e)[:60]
        print(f"❌ {err_msg}")

if working_model:
    print(f"\n✅ SUCCESS: Model '{working_model}' is working!")
    print("\n🚀 Dashboard should work now. Run:")
    print("   python gradio_app.py")
else:
    print("\n❌ FAILURE: No working models found")
    print("\nTroubleshooting:")
    print("• Check API key is valid: https://makersuite.google.com/app/apikeys")
    print("• Check quota limits haven't been exceeded")
    print("• Check internet connection")
    print("• Verify API is enabled for your Google Cloud project")
    sys.exit(1)

print("\n" + "=" * 60)
