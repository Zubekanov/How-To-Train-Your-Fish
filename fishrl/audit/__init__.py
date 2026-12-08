"""Seeded-bug benchmark for the trainer's safety net.

`checks` holds independent checks of the training pipeline, each derived from a class
of bug that reached a long run. `seeded` reintroduces one representative bug per class
at run time. `python -m fishrl.audit` runs every check on the clean code and under each
seeded bug and prints which check catches which bug, and at what cost in games.
"""
