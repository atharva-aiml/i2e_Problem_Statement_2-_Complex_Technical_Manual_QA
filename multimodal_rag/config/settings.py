import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from openai import OpenAI

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

llm = init_chat_model("openai:gpt-4.1")
client = OpenAI()