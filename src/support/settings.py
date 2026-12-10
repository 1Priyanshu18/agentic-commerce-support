import os
from datetime import date

TODAY = date(2026, 1, 15)
RETURN_DAYS = 7
AUTO_REFUND_LIMIT = 2000

DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql://support:support@127.0.0.1:5432/support")
