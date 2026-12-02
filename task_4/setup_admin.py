"""Configure a fixed admin username and Argon2id hash locally without displaying the password."""
from getpass import getpass
from pathlib import Path
import re
from argon2 import PasswordHasher
from argon2.low_level import Type
from dotenv import dotenv_values, set_key

path = Path(__file__).resolve().parent / '.env'
existing = dotenv_values(path) if path.exists() else {}
name = input('Fixed administrator username: ').strip().lower()
if not re.fullmatch(r'[a-z0-9][a-z0-9_.-]{2,39}', name):
    raise SystemExit('Use 3–40 letters, numbers, dots, underscores or hyphens.')
if existing.get('ADMIN_USERNAME') and existing['ADMIN_USERNAME'] != name:
    raise SystemExit('Administrator username is already fixed. Use the original name.')
password = getpass('Administrator password (12–128 characters): ')
if not 12 <= len(password) <= 128 or password != getpass('Confirm password: '):
    raise SystemExit('Passwords must match and be 12–128 characters.')
hash_value = PasswordHasher(time_cost=2, memory_cost=19456, parallelism=1, type=Type.ID).hash(password)
path.touch(exist_ok=True)
set_key(str(path), 'ADMIN_USERNAME', name)
set_key(str(path), 'ADMIN_PASSWORD_HASH', hash_value)
print('Administrator configuration saved in local .env. Restart the server to apply it.')
