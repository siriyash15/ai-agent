"""Ensure pytest always runs in test environment even when .env sets APP_ENV=production."""

import os

os.environ["APP_ENV"] = "test"
os.environ["USE_INMEMORY_DB"] = "true"
