"""Start everything: both MCP servers, the backend and the two pages."""

import socket
import subprocess
import sys
import time

from chat import start_servers

servers = start_servers()
servers.append(subprocess.Popen([sys.executable, "-m", "support.app"]))
try:
    while socket.socket().connect_ex(("127.0.0.1", 8003)):
        time.sleep(0.2)
    options = ["--server.address", "127.0.0.1", "--server.headless", "true"]
    options += ["--client.toolbarMode", "minimal"]
    options += ["--browser.gatherUsageStats", "false"]
    page = "src/support/screens.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", page, *options])
finally:
    for server in servers:
        server.terminate()
