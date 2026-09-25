"""Launch a trace target without credential variables in Instruments metadata."""
import os
import sys

allowed = {"PATH", "HOME", "TMPDIR", "USER", "LOGNAME", "SHELL", "LANG", "PWD",
           "__CF_USER_TEXT_ENCODING", "DEVELOPER_DIR", "SDKROOT", "XDG_CACHE_HOME"}
environment = {key: value for key, value in os.environ.items() if key in allowed or key.startswith("LC_")}
os.execve(sys.argv[1], sys.argv[1:], environment)
