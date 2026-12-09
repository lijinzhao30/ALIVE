"""OURS-only local model client."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.ours import OursHistoryClient


class IPIClient(OursHistoryClient):
    def __init__(self, args):
        super().__init__(args.server_host, args.server_port, args.max_tokens)
