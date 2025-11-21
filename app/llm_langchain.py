from typing import Any, List, Mapping, Optional
import requests

# A minimal LangChain LLM wrapper for local Ollama HTTP API
try:
    from langchain.llms.base import LLM
    from langchain.schema import LLMResult
except Exception:
    LLM = object
    LLMResult = None


class OllamaLLM(LLM):
    """Very small LangChain-compatible LLM wrapper that calls local Ollama HTTP API.
    Falls back to a simple object if langchain is not installed.
    """

    def __init__(self, model: str = "llama2", url: str = "http://localhost:11434/api/generate", max_tokens: int = 512, temperature: float = 0.0):
        self.model = model
        self.url = url
        self.max_tokens = max_tokens
        self.temperature = temperature

    @property
    def _llm_type(self) -> str:
        return "ollama"

    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        resp = requests.post(self.url, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # Parse common shapes
        if isinstance(data, dict) and "text" in data:
            return data["text"]
        if isinstance(data, dict) and "outputs" in data:
            return "\n".join(o.get("content", "") for o in data["outputs"])
        return str(data)

    def _identifying_params(self) -> Mapping[str, Any]:
        return {"model": self.model, "url": self.url}


# Convenience function to create a RetrievalQA chain if LangChain is available
def make_retrieval_chain(retriever, model_name: str = "llama2"):
    try:
        from langchain.chains import RetrievalQA
        from langchain.prompts import PromptTemplate
        # create our LLM wrapper
        llm = OllamaLLM(model=model_name)
        # simple prompt that asks to use context and cite sources
        prompt = PromptTemplate(
            input_variables=["context", "question"],
            template=(
                "You are a helpful assistant. Use the provided CONTEXT to answer the QUESTION. "
                "Cite source filenames inline. If answer not found, say you don't know.\n\n"
                "CONTEXT:\n{context}\n\nQUESTION: {question}\n\nAnswer concisely."
            ),
        )
        chain = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, chain_type_kwargs={"prompt": prompt}, return_source_documents=True)
        return chain
    except Exception:
        return None
