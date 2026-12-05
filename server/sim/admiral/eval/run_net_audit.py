"""Play AdmiralNet seats (admiral_rollout's evaluation) with the logistics audit attached.

    AUDIT_DIR=/tmp/la/net python3 sim/admiral/eval/run_net_audit.py \
        --checkpoint untrained --games 8 --first-seed 1 --workers 4 --max-ticks 800

Takes admiral_rollout.py's arguments. Each game is written to $AUDIT_DIR.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SERVER = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(SERVER, "sim", "admiral", "python"))
import admiral_env  # noqa: E402

CLI = os.path.join(SERVER, "..", "node_modules", "tsx", "dist", "cli.mjs")
admiral_env._default_command = lambda server_dir: (
    ["node", CLI, "sim/admiral/eval/auditServer.ts"],
    False,
)
import admiral_rollout  # noqa: E402

sys.argv = ["admiral_rollout.py"] + sys.argv[1:]
admiral_rollout.main()
