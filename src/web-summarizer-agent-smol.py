from smolagents import CodeAgent, LiteLLMModel, DuckDuckGoSearchTool, VisitWebpageTool, UserInputTool
from IPython.display import Markdown, display
import logging
import os

# ========== CONFIG ==========
# api_key = os.environ.get('GOOGLE_API_KEY')
MODEL_ID = 'qwen2.5:7b-instruct'   # change to your model
API_BASE = 'http://localhost:11434' # 'https://generativelanguage.googleapis.com/v1beta/openai'
CTX_SIZE = 8192
# =============================

# silence logs
logging.getLogger("smolagents").setLevel(logging.INFO)
logging.getLogger("LiteLLM").setLevel(logging.INFO)

# define model
model = LiteLLMModel(
    model_id=f"ollama/{MODEL_ID}",
    api_base=API_BASE,
    num_ctx=CTX_SIZE,
    # api_key=api_key
)

# web search agent
web_search_agent = CodeAgent(
    name="web_search_agent",
    description="""
    you are web search agent. Your skills:
    * you can use your tools to perform web search on a query.
    * you can visit a web page and return its FULL content.
    """,
    model=model,
    tools=[DuckDuckGoSearchTool(), VisitWebpageTool()],
    # verbosity_level=0
)

summary_agent = CodeAgent(
    name='summarry_agent',
    description="""
    * your job is to derive high quality summary from large text.
    * Generate Python code when needed to solve the task.
    * If content is large, write python code to split the content into overlapping chunks and summarize the summaries.
    * IMPORTANT: use full text to derive summary.
    * Python code MUST be within <code></code> block.
    * DON'T use '```' to enclose python code.
    * Summary should be within 1000 characters and have ALL the most important points.
    """,
    model=model,
    tools=[],
    # verbosity_level=0,
)

# manager agent
manager_agent = CodeAgent(
    name="manager_agent",
    description="""
    * You are the manager agent. Your job: orchestrate tools and return EXACT final output only.
    * Find SHORTEST and OPTIMIZED steps to solve the task.
    * Generate Python code when needed to solve the task.
    * Python code MUST be within <code></code> block.
    * DON'T use '```' to enclose python code.
    * UNDERSTAND the return structure from assistants and parse as JSON.
    * If there are any errors, give appropriate instructions to assistant agents to fix those.
    """,
    model=model,
    managed_agents=[web_search_agent, summary_agent],
    tools=[UserInputTool(), DuckDuckGoSearchTool(), VisitWebpageTool()],
    additional_authorized_imports=["json"],
    max_steps=10,
    # verbosity_level=0
)

# ========== MAIN LOOP ==========
print("Multi-Agent Web Summarizer (Ctrl+C to exit)\n")

try:
    while True:
        query = input("\nEnter your query: ").strip()
        if not query:
            continue

        task = f"""
        User query: "{query}".
        Your job: 
        * visit the URL in query
        * get the plain text in the web page
        * summarize the content into 10 most important concepts.
        Output only the 10 bullet points as markdown text.
        """

        try:
            result = manager_agent.run(task, stream=False)
            print("\n--- Summary ---")
            print(result)
        except Exception as e:
            print(f"Error: {e}")

except KeyboardInterrupt:
    print("\n\nExiting. Goodbye! 👋")
