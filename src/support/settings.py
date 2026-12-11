import os
from datetime import date

from dotenv import load_dotenv

load_dotenv()

TODAY = date(2026, 1, 15)
RETURN_DAYS = 7
AUTO_REFUND_LIMIT = 2000

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://support:support@127.0.0.1:5432/support")
MODEL_URL = os.environ.get("MODEL_URL", "http://127.0.0.1:11434/v1")
MODEL = os.environ.get("MODEL", "support-qwen")
ORDERS_PORT = int(os.environ.get("ORDERS_PORT", 8001))
KNOWLEDGE_PORT = int(os.environ.get("KNOWLEDGE_PORT", 8002))
