"""Hosted answer service (build plan phase 3): the `ask` pipeline behind a small HTTP API.

`app.py` is the FastAPI app, `store.py` keeps the daily counters and follow-up history
(Postgres on Render, in memory for local runs and tests).
"""
