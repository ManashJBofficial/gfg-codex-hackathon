"""Direct stdio entry point for a repository-local MCP SDK installation."""
import sys as _bootstrap_sys
from pathlib import Path as _bootstrap_path
_bootstrap_root = str(_bootstrap_path(__file__).resolve().parents[1])
if _bootstrap_root not in _bootstrap_sys.path:
    _bootstrap_sys.path.insert(0, _bootstrap_root)
from pathlib import Path
import site
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
# One-release compatibility with the historic dashboard-local SDK directory.
legacy = root / ".mcpdeps"
if legacy.is_dir():
    site.addsitedir(str(legacy))

from backend.mcp_server import server

if __name__ == "__main__":
    server().run(transport="stdio")
