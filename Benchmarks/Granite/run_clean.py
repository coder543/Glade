"""Launch a trace target without credential variables in Instruments metadata."""
import os
import sys

environment = {key: value for key, value in os.environ.items()
               if not any(word in key.upper() for word in ("TOKEN", "SECRET", "PASSWORD", "API_KEY"))}
os.execve(sys.argv[1], sys.argv[1:], environment)
