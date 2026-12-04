"""Fixed vocabularies for observation encoding.

The card-name vocabulary is derived from the packaged decklist at import time
(the two Dandân printings collapse to one name), so it tracks the deck data while
staying stable within a build. Steps and pending-decision types are fixed lists.
"""
from __future__ import annotations

from fishrl.forgetful_fish import engine as E
from fishrl.forgetful_fish.cards import load_decklist

# Card-name vocabulary (sorted, unique). Falls back to a known 20-name list if the
# data file is somehow absent so the obs layout stays fixed.
_FALLBACK_NAMES = [
    "Accumulated Knowledge", "Brainstorm", "Crystal Spray", "Dandân",
    "Day's Undoing", "Fact or Fiction", "Halimar Depths", "Island",
    "Lonely Sandbar", "Memory Lapse", "Metamorphose", "Mind Bend",
    "Mystic Sanctuary", "Mystical Tutor", "Ponder", "Predict",
    "Svyelunite Temple", "Temple of Epiphany", "The Surgical Bay", "Vision Charm",
]
_names = sorted({c.get("name", "") for c in load_decklist() if c.get("name")})
CARD_NAMES = _names if _names else list(_FALLBACK_NAMES)
NAME_INDEX = {n: i for i, n in enumerate(CARD_NAMES)}
N_NAMES = len(CARD_NAMES)

# Turn steps, plus a pregame slot ("") for the opening before any phase.
STEPS = [""] + list(E._STEPS)
STEP_INDEX = {s: i for i, s in enumerate(STEPS)}
N_STEPS = len(STEPS)

# Every pending decision type a controlled seat can receive.
PENDING_TYPES = [
    "priority", "pay", "choose_play_order", "mulligan", "bottom", "discard",
    "scry", "reorder", "putback", "search_library", "fof_split", "fof_choose",
    "name_card", "choose_text_change", "put_from_hand", "choose_graveyard",
    "choose_targets", "declare_attackers", "declare_blockers", "order_triggers",
]
PENDING_INDEX = {t: i for i, t in enumerate(PENDING_TYPES)}
N_PENDING = len(PENDING_TYPES)

# Who controls a seat, for the critic: the learning policy, a frozen past self, the
# scripted opponents, and each vendored heuristic AI version (read off the engine
# state for AI-driven seats).
CONTROLLERS = ("learner", "past", "random", "attacker") + tuple(E._HEURISTIC_PROFILES)
CONTROLLER_INDEX = {c: i for i, c in enumerate(CONTROLLERS)}
N_CONTROLLERS = len(CONTROLLERS)

# Registered training scenarios, for the critic (a scenario's terminator changes what
# winning means). Mirrors fishrl.train.scenarios' registry (a test pins the two);
# listed here because the scenario package imports the env, which imports the encoder.
SCENARIO_NAMES = (
    "known_threat", "known_threat_random", "board_presence", "deckout", "survive_lethal",
    "survive_lethal_vision", "survive_lethal_single", "fish_war", "response_window",
    "response_window_bend", "protect_the_fish", "removal_in_hand", "deckout_short",
    "deckout_with_fish", "lethal_on_board", "steer_the_top", "undoing_call", "fof_split",
    "fof_pick", "opening_race", "hold_the_answer", "deckout_stack", "read_the_target",
    "tutor_fetch", "arrange_the_top",
)
SCENARIO_INDEX = {s: i for i, s in enumerate(SCENARIO_NAMES)}
N_SCENARIOS = len(SCENARIO_NAMES)
