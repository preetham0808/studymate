import os
from dotenv import load_dotenv
load_dotenv()

# Try IBM watsonx.ai SDK
try:
    from ibm_watsonx_ai.foundation_models import Model
    from ibm_watsonx_ai import Credentials
    _IBM_AVAILABLE = True
except Exception:
    Model = None
    Credentials = None
    _IBM_AVAILABLE = False

# Optional OpenAI fallback
try:
    import openai
    _OPENAI_AVAILABLE = True
except Exception:
    openai = None
    _OPENAI_AVAILABLE = False

class BaseLLMClient:
    def generate(self, prompt: str) -> str:
        raise NotImplementedError

class WatsonxClient(BaseLLMClient):
    def __init__(self, model_id: str = None):
        if not _IBM_AVAILABLE:
            raise RuntimeError("IBM watsonx.ai SDK not available")
        api_key = os.getenv("IBM_API_KEY")
        url = os.getenv("IBM_URL")
        model_id = model_id or os.getenv("IBM_MODEL_ID") or "mixtral-8x7b-instruct"
        if not api_key or not url:
            raise RuntimeError("Set IBM_API_KEY and IBM_URL in environment to use WatsonxClient")
        creds = Credentials(apikey=api_key)
        self.model = Model(
            api_key=api_key,
            service_url=url,
            model_id=model_id
        )

    def generate(self, prompt: str) -> str:
        # different SDKs have varying signatures; attempt common ones
        try:
            out = self.model.generate(prompt)
            if isinstance(out, str):
                return out.strip()
            return str(out).strip()
        except Exception as e:
            raise RuntimeError("Watsonx generation failed: "+str(e))

class OpenAIClient(BaseLLMClient):
    def __init__(self):
        if not _OPENAI_AVAILABLE:
            raise RuntimeError("openai package not installed")
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("Set OPENAI_API_KEY environment variable to use OpenAIClient")
        openai.api_key = key

    def generate(self, prompt: str) -> str:
        # use a lightweight completion request for compatibility
        resp = openai.ChatCompletion.create(
            model=os.getenv("OPENAI_MODEL","gpt-4o-mini"),
            messages=[{"role":"user","content":prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        # extract assistant reply
        return resp["choices"][0]["message"]["content"].strip()

class DummyClient(BaseLLMClient):
    def generate(self, prompt: str) -> str:
        # safe fallback for demo/testing
        header = "StudyMate (demo mode): LLM not configured.\n\n"
        guidance = ("To enable full answers, set either OPENAI_API_KEY (for OpenAI) or "
                    "IBM_API_KEY/IBM_URL (for IBM watsonx.ai) in your environment.\n\n")
        # Return a short 'I don't know' style answer to respect prompt directive
        return header + guidance + "I cannot answer the question because no LLM credentials were provided."

def get_best_client():
    # prefer IBM if configured, then OpenAI, else Dummy
    if _IBM_AVAILABLE and os.getenv("IBM_API_KEY") and os.getenv("IBM_URL"):
        try:
            return WatsonxClient()
        except Exception:
            pass
    if _OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
        try:
            return OpenAIClient()
        except Exception:
            pass
    return DummyClient()
