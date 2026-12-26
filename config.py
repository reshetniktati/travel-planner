import os

from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


# Завантаження змінних середовища
load_dotenv()


# Шляхи до файлів проєкту
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

DB_PATH = BASE_DIR / "agent_state.db"
CHROMA_PATH = BASE_DIR / "chroma_db"
TRAJECTORY_PATH = RESULTS_DIR / "trajectory.json"


# Конфігурація моделей
OPENAI_MODEL = os.environ["OPENAI_MODEL"]
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]


# Захисні механізми ReAct
MAX_STEPS = int(os.environ["MAX_STEPS"])
TIMEOUT_SECONDS = int(os.environ["TIMEOUT_SECONDS"])

MAX_REPEATED_CALLS = int(
    os.environ["MAX_REPEATED_CALLS"]
)


# Захисні механізми Plan-and-Execute
MAX_PLAN_ITERATIONS = int(
    os.environ["MAX_PLAN_ITERATIONS"]
)

MAX_REPLANS = int(os.environ["MAX_REPLANS"])


# Конфігурація Agentic RAG
MAX_RAG_CALLS = int(os.environ["MAX_RAG_CALLS"])
RAG_TOP_K = int(os.environ["RAG_TOP_K"])


# Ініціалізація мовної моделі
llm = ChatOpenAI(
    model=OPENAI_MODEL,
    timeout=TIMEOUT_SECONDS,
    max_retries=0
)