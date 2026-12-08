"""Seeded-bug benchmark for the trainer's safety net.

`checks` holds independent checks of the game side of the pipeline (rules,
observations, actions, returns) and `runs` of the trainer itself (command line,
restart, report rows, worker processes), each derived from a class of bug that
reached a long run. `seeded` reintroduces representative bugs of each class at run
time. `python -m fishrl.audit` runs every check on the clean code and under each
seeded bug and prints which check catches which bug, and at what cost in games.
"""
