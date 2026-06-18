import os
import anthropic
from typing import List, Dict, Generator
from src.vector_store import VectorStore

_client = None


def get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return _client


SYSTEM_PROMPT = """You are a precise document assistant. Answer the user's question using ONLY the context passages provided below.

Rules:
- Base every claim on the provided context. Do not hallucinate.
- If the context does not contain the answer, say so clearly.
- Cite the source document name when referencing specific information (e.g., "[Source: report.pdf]").
- Be concise and structured. Use bullet points or numbered lists when helpful.
"""


def build_context_block(hits: List[Dict]) -> str:
    lines = []
    for i, hit in enumerate(hits, 1):
        lines.append(f"[Passage {i} | Source: {hit['source']} | Relevance: {hit['score']}]")
        lines.append(hit["text"])
        lines.append("")
    return "\n".join(lines)


def stream_answer(
    query: str,
    vector_store: VectorStore,
    chat_history: List[Dict],
    n_results: int = 5,
) -> Generator[str, None, None]:
    hits = vector_store.search(query, n_results=n_results)

    if not hits:
        yield "No relevant content found in the uploaded documents. Please upload documents first."
        return

    context_block = build_context_block(hits)
    user_message = f"Context:\n{context_block}\n\nQuestion: {query}"

    messages = []
    for turn in chat_history[-6:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_message})

    client = get_client()
    with client.messages.stream(
        model="claude-haiku-4-5-20251001",
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
