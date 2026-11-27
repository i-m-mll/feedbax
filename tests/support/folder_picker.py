"""A folder dialog for tests: it chooses the folder written in the file it is given, and is cancelled when there is none."""

import sys
from pathlib import Path

choice = Path(sys.argv[1])
if choice.exists():
    print(choice.read_text().strip())
