"""YAM + Sharpa simulator process: one episode of a dex-agent-bench task in Isaac Lab-Arena.

Runs only with the Isaac Lab-Arena environment's Python (services/yam/process.py starts it through
dex-agent-bench's own launch line). The simulator is built at reset, when the layout is known
(services/yam/session.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).absolute().parents[2]   # the RAX tree this package is linked into
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--collection", type=int, choices=(0, 1), required=True,
                        help="0: exploration layouts; 1: the held-out evaluation layouts")
    parser.add_argument("--episode-timeout-seconds", type=int, default=0)
    parser.add_argument("--depth", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    from services.simulator.rpc import serve
    from services.yam.session import YamSession

    session = YamSession(output, args.task, args.collection, include_depth=args.depth)
    print(json.dumps({"event": "environment_loaded", "task": args.task, "collection": args.collection}), flush=True)
    try:
        serve(session, args.port, episode_timeout_seconds=args.episode_timeout_seconds)
    finally:
        try:
            if session.episode_id is not None:
                session.finish(session.finish_reason or "process_exit")
        finally:
            session.close()
            sys.stdout.flush()
            os._exit(0)          # Kit can hang on a normal exit; the results are on disk


if __name__ == "__main__":
    main()
