#!/usr/bin/env python3
"""
multi_agent_full_summarizer_fixed.py
Works with smolagents 1.21 (CodeAgent + MultiStepAgent) and an OpenAI-compatible server (e.g. Ollama).
"""
import argparse
from textwrap import dedent
from typing import List

from smolagents import CodeAgent, MultiStepAgent, tool
from smolagents.models import OpenAIServerModel

# ---------------------------
# Tools (docstrings must describe every arg & return)
# ---------------------------

@tool
def fetch_full_html(url: str, timeout: int = 30) -> str:
    """
    Fetch the full HTML content of a webpage.

    Args:
        url (str): The URL to fetch.
        timeout (int): HTTP request timeout in seconds.

    Returns:
        str: Raw HTML of the page (UTF-8 text).
    """
    import requests
    headers = {"User-Agent": "smolagents/1.0 (+https://huggingface.co/docs/smolagents)"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text


@tool
def html_to_text(html: str) -> str:
    """
    Convert HTML to readable plain text.

    Args:
        html (str): Raw HTML content.

    Returns:
        str: Plain text extracted from the HTML (scripts/styles removed).
    """
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html or "", "html.parser")
    for bad in soup(["script", "style", "noscript"]):
        bad.decompose()
    text = soup.get_text(separator="\n")
    # Normalize whitespace lightly
    import re
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


@tool
def chunk_text(text: str, max_chars: int = 12000, overlap: int = 500) -> List[str]:
    """
    Split text into overlapping character chunks.

    Args:
        text (str): Full text to split.
        max_chars (int): Maximum chars per chunk.
        overlap (int): Number of overlapping chars between consecutive chunks.

    Returns:
        List[str]: List of text chunks covering the input text with the specified overlap.
    """
    chunks: List[str] = []
    if not text:
        return chunks
    n = len(text)
    i = 0
    while i < n:
        end = min(i + max_chars, n)
        chunks.append(text[i:end])
        if end == n:
            break
        i = max(0, end - overlap)
    return chunks


# ---------------------------
# Create agents (CodeAgent for each role)
# ---------------------------

# Model wrapper for OpenAI-compatible endpoints (Ollama via /v1)
# Replace model_id/api_base as needed on your machine
def build_model(model_id: str, api_base: str):
    return OpenAIServerModel(model_id=model_id, api_base=api_base, api_key="ollama")

# We'll instantiate model in main() after parsing args.


# ---------------------------
# Concrete Manager subclass
# ---------------------------

class ManagerAgent(CodeAgent):
    """
    Concrete MultiStepAgent that sets a strict system prompt.
    """

    def initialize_system_prompt(self) -> str:
        # return dedent(
        #     """
        #     You are the 'manager' agent. Coordinate the managed agents: fetcher, cleaner, chunker, summarizer.
        #     Follow these rules strictly:

        #     1) Use only the provided managed agents and their tools: fetch_full_html(url),
        #        html_to_text(html), chunk_text(text, max_chars, overlap).
        #     2) NEVER emit free-form Python for orchestration. To perform actions, call the agents/tools
        #        using an explicit invocation format like:
        #          fetcher.fetch_full_html("https://example.com")
        #          cleaner.html_to_text(html_variable)
        #          chunker.chunk_text(text_variable, max_chars=12000, overlap=500)
        #     3) Do NOT output intermediate data to the user. Only return the final merged summary.
        #     4) For each chunk ask the summarizer for 4–7 concise bullets, then ask summarizer to merge
        #        all partial summaries into 7–12 bullets + a 2–3 sentence TL;DR.
        #     5) If input is invalid or an error occurs, return a short error message (1-2 lines).

        #     Output format required (final response only):
        #     - 7-12 bullet lines (each starting with "- ")
        #     - A final TL;DR paragraph (2-3 sentences)
        #     """
        # )
        return """
        You are the 'manager' agent. Coordinate fetcher, cleaner, chunker, summarizer.

        Rules:
        - Always use subagents' tools.
        - Return only the final merged summary (7–12 bullets + TL;DR).
        - Never hallucinate extra facts.
        """


# ---------------------------
# Main orchestration & CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Multi-agent full-page summarizer (smolagents 1.21)")
    parser.add_argument("url", help="URL to summarize")
    parser.add_argument("--api-base", default="http://localhost:11434/v1", help="OpenAI-compatible base URL (Ollama)")
    parser.add_argument("--model", default="gemma3:4b-it-qat", help="Model id (Ollama model tag)")
    parser.add_argument("--max-steps", type=int, default=20, help="Max steps for manager agent")
    parser.add_argument("--chunk-size", type=int, default=12000, help="Characters per chunk")
    parser.add_argument("--chunk-overlap", type=int, default=500, help="Overlap characters per chunk")
    args = parser.parse_args()

    model = build_model(model_id=args.model, api_base=args.api_base)

    # Agents
    fetcher = CodeAgent(
        tools=[fetch_full_html],
        model=model,
        name="fetcher",
        description="Fetches HTML using fetch_full_html(url).",
        max_steps=6,
    )

    cleaner = CodeAgent(
        tools=[html_to_text],
        model=model,
        name="cleaner",
        description="Converts HTML -> text using html_to_text(html).",
        max_steps=4,
    )

    chunker = CodeAgent(
        tools=[chunk_text],
        model=model,
        name="chunker",
        description="Splits long text using chunk_text(text, max_chars, overlap).",
        max_steps=4,
    )

    summarizer = CodeAgent(
        tools=[],
        model=model,
        name="summarizer",
        description="Produces partial summaries for text chunks and merges them to final summary.",
        max_steps=6,
    )

    # Instantiate the ManagerAgent — pass 'tools' (required positional arg) and managed_agents
    manager = ManagerAgent(
        tools=[],  # manager itself has no direct tools; this fixes the missing 'tools' error
        model=model,
        managed_agents=[fetcher, cleaner, chunker, summarizer],
        max_steps=args.max_steps,
        name="manager",
        description="Top-level orchestrator for multi-agent summarization.",
    )

    # Manager prompt that instructs the manager how to use managed agents
    prompt = dedent(f"""
    Task: Summarize the full content of this URL: {args.url}

    Steps (manager MUST follow these exactly):
    1) Call fetcher.fetch_full_html("{args.url}") to get full HTML.
    2) Call cleaner.html_to_text(...) to get plain text.
    3) If text > {args.chunk_size} chars call chunker.chunk_text(text, max_chars={args.chunk_size}, overlap={args.chunk_overlap}) to get chunks.
    4) For each chunk call summarizer with a short prompt to produce 4-7 bullet points (faithful, concise).
    5) After gathering all partial summaries, call summarizer again to merge into:
       - 7-12 bullet points (no duplication)
       - 2-3 sentence TL;DR at the end
    6) Return ONLY the final merged summary (bullets + TL;DR). No extra commentary.
    """)

    try:
        final = manager.run(prompt)
        print("\n==== FINAL MERGED SUMMARY ====\n")
        print(final)
    except Exception as e:
        print("Manager run failed:", str(e))
        print("Hint: check agent logs and that Ollama/OpenAI endpoint is reachable. Also ensure smolagents==1.21.")

if __name__ == "__main__":
    main()







# import argparse
# import json
# import re
# from typing import List

# import requests
# from bs4 import BeautifulSoup

# try:
#     import trafilatura
# except ImportError:
#     trafilatura = None

# from smolagents import (
#     tool,
#     VisitWebpageTool,
#     ToolCallingAgent,
#     CodeAgent,
#     OpenAIServerModel,
# )

# # -----------------------
# # Tools
# # -----------------------

# @tool
# def fetch_full_html(url: str, timeout: int = 30) -> str:
#     """
#     Fetch the full HTML of a webpage.

#     Args:
#         url (str): The URL of the webpage to fetch.
#         timeout (int): Timeout for the HTTP request in seconds.

#     Returns:
#         str: The full HTML content of the page.
#     """
#     headers = {"User-Agent": "smolagents/1.0 (+https://huggingface.co/docs/smolagents)"}
#     resp = requests.get(url, headers=headers, timeout=timeout)
#     resp.raise_for_status()
#     return resp.text

# @tool
# def html_to_text(html: str) -> str:
#     """
#     Clean HTML to plain text using main-content extraction (trafilatura if available),
#     then fallback to tag stripping and whitespace normalization.

#     Args:
#         html (str): The HTML content to clean.

#     Returns:
#         str: The full HTML content of the page.
#     """
#     raw = html or ""
#     if trafilatura:
#         try:
#             extracted = trafilatura.extract(
#                 raw,
#                 include_tables=False,
#                 include_images=False,
#                 with_metadata=False,
#                 favor_recall=False,
#             )
#             if extracted and len(extracted.strip()) > 0:
#                 return _normalize_ws(extracted)
#         except Exception:
#             pass
#     # Fallback: strip tags
#     try:
#         soup = BeautifulSoup(raw, "html.parser")
#         for bad in soup(["script", "style", "noscript"]):
#             bad.decompose()
#         text = soup.get_text(separator="\n")
#         return _normalize_ws(text)
#     except Exception:
#         return _normalize_ws(raw)

# def _normalize_ws(s: str) -> str:
#     s = re.sub(r"\r\n", "\n", s)
#     s = re.sub(r"[ \t]{2,}", " ", s)
#     s = re.sub(r"\n{3,}", "\n\n", s)
#     return s.strip()

# def chunk_text(text: str, max_chars: int = 12000, overlap: int = 500) -> List[str]:
#     """
#     Character-based chunking with overlap to preserve context; adjust for model context.
#     """
#     chunks = []
#     n = len(text)
#     i = 0
#     while i < n:
#         end = min(i + max_chars, n)
#         chunks.append(text[i:end])
#         if end == n:
#             break
#         i = max(0, end - overlap)
#     return chunks

# def build_chunk_summary_prompt(url: str, chunk: str) -> str:
#     return f"""
# Summarize this webpage section from {url}.

# - Keep important facts and entities.
# - Use 4-7 concise bullet points.
# - Avoid boilerplate/ads.
# - Be faithful to the text.

# SECTION:
# {chunk}
# """.strip()

# def build_merge_prompt(url: str, partial_summaries: List[str]) -> str:
#     jam = "\n\n-----\n\n".join(partial_summaries)
#     return f"""
# You will merge multiple partial summaries (from different sections of the same page) into a single, clean summary.

# Requirements:
# - 7-12 bullet points covering all key ideas without duplication.
# - End with a 2-3 sentence TL;DR.
# - Avoid hallucinations; only use provided content.

# SOURCE URL: {url}

# PARTIAL SUMMARIES:
# {jam}
# """.strip()

# # -----------------------
# # Main
# # -----------------------

# def main():
#     parser = argparse.ArgumentParser(description="Full-content multi-agent summarizer with smolagents + Ollama.")
#     parser.add_argument("url", help="Web page URL to summarize")
#     parser.add_argument("--api-base", default="http://localhost:11434/v1", help="OpenAI-compatible base URL (Ollama)")
#     parser.add_argument("--model", default="gemma3:4b-it-qat", help="Ollama model name/tag")
#     parser.add_argument("--max-steps", type=int, default=30, help="Max manager reasoning/tool steps")
#     parser.add_argument("--chunk-size", type=int, default=12000, help="Max characters per chunk")
#     parser.add_argument("--chunk-overlap", type=int, default=500, help="Overlap characters between chunks")
#     parser.add_argument("--max-out-tokens", type=int, default=1024, help="Max tokens for final outputs")
#     args = parser.parse_args()

#     # Model: OpenAI-compatible to hit Ollama's /v1 endpoints
#     model = OpenAIServerModel(
#         model_id=args.model,
#         api_base=args.api_base,
#         api_key="ollama",  # placeholder; Ollama ignores it
#     )

#     # Fetch agent: prefer full HTML tool to avoid truncation; VisitWebpageTool is available as fallback/inspection
#     fetch_agent = CodeAgent(
#         tools=[VisitWebpageTool(max_output_length=2_000_000), fetch_full_html],
#         model=model,
#         max_steps=10,
#         name="fetcher",
#         description="Downloads webpages; use fetch_full_html(url) to get complete HTML (no truncation).",
#     )

#     # Clean agent: convert HTML to plain text with main-content extraction
#     clean_agent = CodeAgent(
#         tools=[html_to_text],
#         model=model,
#         max_steps=6,
#         name="cleaner",
#         description="Cleans HTML to plain text using robust extraction.",
#     )

#     # Summarizer agent: uses the model to produce summaries for given text
#     summarizer_agent = CodeAgent(
#         tools=[],  # no external tools needed; the agent will answer directly
#         model=model,
#         max_steps=4,
#         name="summarizer",
#         description="Summarizes provided text faithfully with bullets and TL;DR.",
#     )

#     # managed_fetch = ManagedAgent(agent=fetch_agent, name="fetcher", description="Fetch full HTML")
#     # managed_clean = ManagedAgent(agent=clean_agent, name="cleaner", description="Clean HTML to text")
#     # managed_summ = ManagedAgent(agent=summarizer_agent, name="summarizer", description="Summarize text chunks and merge")

#     # Manager: plans, calls subagents, and runs map–reduce summarization over full content
#     manager = CodeAgent(
#         tools=[],  # manager writes small Python to orchestrate
#         model=model,
#         managed_agents=[fetch_agent, clean_agent, summarizer_agent],
#         max_steps=args.max_steps,
#         additional_authorized_imports=["json", "re"],
#         verbosity_level=1,
#     )

#     # High-level instruction for the manager agent
#     plan = f"""
# Task: Summarize the full content of this URL: {args.url}

# Orchestration requirements:
# 1) Use the 'fetcher' managed agent and prefer fetch_full_html("{args.url}") to retrieve the complete HTML (avoid truncation). If it fails, you may inspect with VisitWebpageTool, but the final pipeline must use the full HTML. 
# 2) Send the HTML to the 'cleaner' managed agent's html_to_text() to get plain text.
# 3) If the text exceeds the model context, split into character chunks of size {args.chunk_size} with {args.chunk_overlap} overlap using short Python code.
# 4) For each chunk, ask the 'summarizer' managed agent to produce a partial summary (4-7 bullets, faithful, no fluff) using a clear prompt.
# 5) Merge all partial summaries by asking the 'summarizer' agent to produce:
#    - 7-12 bullet points covering all key ideas without duplication.
#    - A 2-3 sentence TL;DR at the end.
# 6) Return only the final merged summary.

# Implementation details:
# - Keep code minimal and robust; handle empty or tiny pages gracefully.
# - Do not drop chunks; ensure 100% coverage of retrieved text.
# - Avoid hallucinations and do not add external facts.
# """

#     final_summary = manager.run(plan)
#     print("\n" + final_summary + "\n")

# if __name__ == "__main__":
#     main()
