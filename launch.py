import socket, sys, subprocess, time, webbrowser
from pathlib import Path
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
url = f'http://127.0.0.1:{port}'
proc = subprocess.Popen([sys.executable, '-B', '-u', 'app/web_demo.py', '--port', str(port)],cwd=Path(__file__).resolve().parent)
try:
    for _ in range(180):
        if proc.poll() is not None:
            break
        try:
            with socket.create_connection(('127.0.0.1',port),timeout=.3):
                print(url, flush=True)
                webbrowser.open(url)
                break
        except OSError:
            time.sleep(.5)
    sys.exit(proc.wait())
finally:
    if proc.poll() is None:
        proc.terminate()
