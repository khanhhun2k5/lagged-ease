import subprocess
import sys
from pathlib import Path

SCRIPTS = ["simulations", "danube", "finance", "stability", "descriptive", "figures"]

if __name__ == "__main__":
    for script in SCRIPTS:
        path = Path(__file__).with_name(f"{script}.py")
        subprocess.run([sys.executable, str(path)], check=True)
