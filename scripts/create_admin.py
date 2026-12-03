#!/usr/bin/env python3
"""
scripts/create_admin.py
-----------------------
Phase 15: Headless CLI helper to create a verified System Administrator account
without requiring SMTP or hardcoding any default password.

Usage:
    ./venv/bin/python scripts/create_admin.py --username admin --email admin@example.com
"""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from services.auth_db import (
    AuthDatabase,
    AuthError,
    AuthenticatedUser,
    get_default_auth_db_path,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create a verified System Administrator account in the Local AI Document System SQLite DB."
    )
    parser.add_argument("--username", required=True, help="Admin username (3-40 chars)")
    parser.add_argument("--email", required=True, help="Admin email address")
    parser.add_argument("--full-name", default="System Administrator", help="Admin display name")
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional path to auth SQLite DB (defaults to LOCALAI_AUTH_DB_PATH or standard app path).",
    )
    args = parser.parse_args(argv)

    pw1 = getpass.getpass("Admin password (min 8 chars, upper/lower/digit): ")
    pw2 = getpass.getpass("Confirm password: ")
    if pw1 != pw2:
        print("Error: Passwords do not match.", file=sys.stderr)
        return 1

    db_path = Path(args.db_path) if args.db_path else get_default_auth_db_path()
    db = AuthDatabase(db_path=db_path)

    try:
        if not db.has_any_users():
            user = db.register_user(
                username=args.username,
                email=args.email,
                password=pw1,
                full_name=args.full_name,
            )
        else:
            # Bootstrap a CLI system actor with admin role for audited admin provisioning
            cli_actor = AuthenticatedUser(
                user_id="cli_operator",
                tenant_id="cli_system",
                username="cli_operator",
                email="cli@localhost",
                full_name="CLI Operator",
                role="admin",
            )
            user = db.create_user_by_admin(
                cli_actor,
                username=args.username,
                email=args.email,
                password=pw1,
                full_name=args.full_name,
                role="admin",
                force_verified=True,
            )
    except AuthError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print(
        f"Created verified admin account: username={user.username!r}, "
        f"email={user.email!r}, role={user.role!r}, tenant_id={user.tenant_id!r}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
