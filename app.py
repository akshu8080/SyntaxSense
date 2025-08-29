# syntaxsense-backend/app.py
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
from dotenv import load_dotenv
import requests # For making HTTP requests to the Router.ai API

# Load environment variables from the .env file
load_dotenv()

app = Flask(__name__)
CORS(app) # Enable CORS for all routes

# --- Router.ai API Configuration ---
ROUTER_AI_API_KEY = os.getenv("ROUTER_AI_API_KEY")
ROUTER_AI_MODEL_ID = os.getenv("ROUTER_AI_MODEL_ID") # e.g., "deepseek/deepseek-r1-0528-qwen3-8b"

if not ROUTER_AI_API_KEY:
    raise ValueError("ROUTER_AI_API_KEY environment variable not set in .env file.")
if not ROUTER_AI_MODEL_ID:
    raise ValueError("ROUTER_AI_MODEL_ID environment variable not set in .env file.")

# Router.ai API endpoint for chat completions
ROUTER_AI_API_URL = "https://openrouter.ai/api/v1/chat/completions"
HEADERS = {
    "Authorization": f"Bearer {ROUTER_AI_API_KEY}", # Router.ai typically uses "Bearer" token
    "Content-Type": "application/json"
}

def query_router_ai_model(model_id, prompt_text):
    """
    Sends a chat completion request to the Router.ai API.
    """
    print(f"Sending request to Router.ai for model: {model_id}")

    payload = {
        "model": model_id,
        "messages": [
            {"role": "user", "content": prompt_text}
        ],
        "temperature": 0.7,
        "max_tokens": 700,
        "top_p": 0.9,
        "stream": False # We want a single response, not a stream
    }

    # Added a timeout of 60 seconds to prevent connection abortion for long responses
    response = requests.post(ROUTER_AI_API_URL, headers=HEADERS, json=payload, timeout=60)
    response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
    response_data = response.json()

    if response_data and 'choices' in response_data and len(response_data['choices']) > 0:
        if 'message' in response_data['choices'][0] and 'content' in response_data['choices'][0]['message']:
            return response_data['choices'][0]['message']['content']
        else:
            raise Exception(f"Router.ai response missing 'message' or 'content': {response_data}")
    else:
        raise Exception(f"Router.ai returned an empty or unexpected response: {response_data}")


# --- Flask Routes ---

@app.route('/review_code', methods=['POST'])
def review_code():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    code_to_review = data.get('code')
    # In this version, we DO NOT extract 'language' from the request,
    # as the original frontend does not send it.

    if not code_to_review:
        return jsonify({"error": "No code provided"}), 400

    print(f"Received code for review (first 200 chars):\n{code_to_review[:200]}...")

    try:
        # Craft the prompt for the DeepSeek model.
        # The prompt is now generic, as no specific language is provided by the frontend.
        # --- MODIFIED PROMPT FOR CONCISENESS AND CORRECTED CODE ---
        prompt_template = f"""
        You are an expert AI code reviewer named SyntaxSense. Your goal is to help developers improve their code.
        Provide a **concise and brief** code review for the following code.
        Focus only on the **most important issues and suggestions**.
        Avoid overly detailed explanations for simple or trivial code.
        Use a structured format with clear, short bullet points.

        Review the code for:
        -   **Bugs/Errors:** (If found, explain briefly)
        -   **Improvements:** (e.g., readability, best practices, minor optimizations)

        If any **bugs** are found, also provide the **corrected code** in a separate, well-structured code block.
        The corrected code block should be clearly labeled "Corrected Code:" and use appropriate syntax highlighting.
        If no bugs are found, do not include a "Corrected Code:" section.

        Code to review:
        ```
        {code_to_review}
        ```

        Review:
        """
        # --- END MODIFIED PROMPT ---

        ai_review = query_router_ai_model(ROUTER_AI_MODEL_ID, prompt_template)

        print("AI Review Generated Successfully.")
        return jsonify({"review": ai_review})

    except requests.exceptions.RequestException as req_err:
        print(f"HTTP Request Error calling Router.ai API: {req_err}")
        if req_err.response is not None:
            if req_err.response.status_code == 401:
                return jsonify({"error": "Failed to get AI review from Router.ai: Unauthorized. Check your API key."}), 401
            elif req_err.response.status_code == 404:
                return jsonify({"error": "Failed to get AI review from Router.ai: Model Not Found or Invalid Endpoint. Check ROUTER_AI_MODEL_ID."}), 404
            elif req_err.response.status_code == 429:
                return jsonify({"error": "Failed to get AI review from Router.ai: Rate Limit Exceeded. Try again shortly."}), 429
            else:
                return jsonify({"error": f"Failed to get AI review from Router.ai: HTTP Error {req_err.response.status_code}. Details: {req_err.response.text}"}), req_err.response.status_code
        else:
            return jsonify({"error": f"Failed to get AI review from Router.ai: Network or unknown error. Details: {req_err}"}), 500
    except Exception as e:
        print(f"General Error during AI model processing: {e}")
        return jsonify({"error": f"An unexpected error occurred during AI review processing: {e}. Please try again."}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
