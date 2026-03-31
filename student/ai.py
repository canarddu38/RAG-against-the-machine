from .data_models import MinimalSource

from .exceptions import LLMException, LogType, log_message
from .indexer import retrieve_chunks
from ollama import Client


class AI:
    """
    AI class to interface with a local language model serving an API similar
    to Ollama.
    """
    def __init__(self) -> None:
        """
        Initializes the AI wrapper. Setups the model name and the client.
        """
        self.model_name = "qwen3:0.6b"
        self.client = Client(host="http://localhost:11434", headers={})
        log_message(f"Loaded model {self.model_name}!", LogType.SUCCESS)

    def RAG(self, query: str, k: int = 3,
            max_length: int = 1024) -> tuple[str, float]:
        """
        Given a query, retrieve relevant chunks and generate a response from
        the language model.

        Args:
            query (str): The user query.
            k (int): Number of top documents to retrieve. Defaults to 3.
            max_length (int): Maximum length of tokens to predict. Defaults to
            100.

        Returns:
            tuple[str, float]: A tuple containing the plain text answer and the
            generation time in seconds.
        """
        found_files: list[MinimalSource] = []
        chunks = retrieve_chunks(query, found_files, k=k)[::-1]

        # context
        context = "\n\n".join(
            f"[Document {len(chunks) - i}]\n{chunk}"
            for i, chunk in enumerate(chunks)
        )

        examples = [
            ("Where can I find information about using generative models \
in vLLM?", "Information about using generative models in vLLM can be found \
on the generative models page, as referenced in the supported models \
documentation."),
            ("What conditions must be met for vLLM's ModelRunner to use CUDA \
graphs instead of the regular model?", "Two conditions must be met: \
`prefill_meta` must be `None` and \
`decode_meta.use_cuda_graph` must be `True`. When both conditions are \
satisfied, the ModelRunner uses `self.graph_runners[virtual_engine]` \
instead of `self.model`."),
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant. "
                    "Answer in plain text only, do not use markdown, "
                    "code blocks, or formatting symbols. "
                    "Just provide direct instructions or explanations."
                ),
            }
        ]
        for q, a in examples:
            messages.append({"role": "user", "content": q})
            messages.append({"role": "assistant", "content": a})

        messages.append(
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{query}",
            }
        )

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {
                "num_gpu": 99,
                "num_predict": max(max_length, 512),
                "repeat_penalty": 1.15,
                "enable_thinking": False,
                "temperature": 0.0
            },
        }

        try:
            response = self.client.chat(**payload)  # type: ignore
            answer = (
                response.message.content
                if hasattr(response, "message")
                else response.get("message", {}).get("content", "")
            )
            total_compute_time = (
                response.total_duration - response.load_duration
            )
            total_compute_time /= 1000000000
        except Exception as e:
            raise LLMException(f"Failed to communicate with Ollama: {e}")
        return answer.strip(), total_compute_time
