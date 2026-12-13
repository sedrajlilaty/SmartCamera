import argparse
import getpass

from sqlalchemy import select

from backend.database import SessionLocal
from backend.models import Admin
from backend.security import hash_password


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an attendance administrator.")
    parser.add_argument("username", help="Unique administrator username")
    args = parser.parse_args()
    username = args.username.strip()
    if not username:
        raise SystemExit("Username cannot be empty.")
    password = getpass.getpass("Password: ")
    confirmation = getpass.getpass("Confirm password: ")
    if not password:
        raise SystemExit("Password cannot be empty.")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")

    with SessionLocal() as db:
        if db.scalar(select(Admin).where(Admin.username == username)) is not None:
            raise SystemExit("That username already exists.")
        db.add(Admin(username=username, password_hash=hash_password(password)))
        db.commit()
    print(f"Administrator '{username}' created.")


if __name__ == "__main__":
    main()
