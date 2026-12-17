lab/triage/
  schemas.py   # Pydantic models
  data.py      # fake orders, FAQ, delivery zones (plain dicts)
  tools.py     # the @oq.tool functions
  agent.py     # classify, tool loop, handoff rules
  run.py       # CLI: runs messages, prints the trace table
  messages.jsonl   # 10 test messages with the expected intent