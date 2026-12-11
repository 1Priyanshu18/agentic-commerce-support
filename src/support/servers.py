import socket
import subprocess
import sys
import time


def start(module, port):
    """Run a module in the background and wait until it answers on its port."""
    server = subprocess.Popen(
        [sys.executable, "-m", module], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    while socket.socket().connect_ex(("127.0.0.1", port)):
        if server.poll() is not None:
            raise RuntimeError(f"{module} did not start")
        time.sleep(0.2)
    return server
