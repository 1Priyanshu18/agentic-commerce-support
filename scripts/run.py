"""Start everything: both MCP servers, the backend and the two pages."""

import subprocess
import sys

from chat import start_servers

from support.servers import start

servers = start_servers()
try:
    servers.append(start("support.app", 8003))
    options = ["--server.address", "127.0.0.1", "--server.headless", "true"]
    options += ["--client.toolbarMode", "minimal"]
    options += ["--browser.gatherUsageStats", "false"]
    page = "src/support/screens.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", page, *options])
finally:
    for server in servers:
        server.terminate()
