"""xRLHF as a VERL v0.10.0 plugin.

``xrlhf.scheduler`` and ``xrlhf.accounting`` are pure Python (no Ray, torch or vLLM), so the
planning logic can be tested anywhere. ``xrlhf.runtime`` binds them to VERL and is only imported
inside a VERL environment. ``python -m xrlhf.train`` wires the trainer, router, client and agent
loop into VERL explicitly; nothing is registered at ``import verl``.
"""

__version__ = "0.1.0"
