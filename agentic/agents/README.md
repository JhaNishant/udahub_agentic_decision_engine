# Specialized agents

`decision.py` contains the structured OpenAI compatible adapter used by the Classifier, Resolution, and Escalation agents. Live credentials and endpoint routing come from Vocareum. The remaining specialized agents are explicit custom nodes in `agentic/workflow.py`, where their state transitions can be inspected through LangGraph session history.
