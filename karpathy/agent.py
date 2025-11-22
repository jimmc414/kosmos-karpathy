import os
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from .tools import delegate_task
from .utils import load_instructions

# Load .env from the karpathy directory (parent of this file)
_env_path = Path(__file__).parent / ".env"
load_dotenv(_env_path)

# Configuration
MODEL = os.getenv("AGENT_MODEL")
if not MODEL:
    raise ValueError(
        "AGENT_MODEL environment variable is not set. "
        "Please create a .env file in the karpathy directory with AGENT_MODEL defined. "
        "See karpathy/.env.example for reference."
    )

# Main agent
main_agent = LlmAgent(
    name="MainAgent",
    model=LiteLlm(model=MODEL),
    description="The main agent that makes sure the user's machine learning requests are successfully fulfilled",
    instruction=load_instructions("main_agent"),
    tools=[delegate_task],
    output_key="final_output",
)