"""Heuristic v1.3.2 islandless (profile "heuristic_1_3_2"): v1.3.1 deckout control,
which also plays its Islands once they cannot let opposing fish win: against an
opponent publicly seen to be islandless, or in the last few draws of the library."""
from . import ai_v1_3 as base
from . import ai_v1_3_1 as control
from . import engine as E
from .ai_v1_3 import choose_blocks, choose_trigger_target
from .ai_v1_3_1 import card_value, choose_attackers, choose_discards

_ISLANDS = ("Island", "Mystic Sanctuary")
_QUIET = (" draws ", "Turn ")   # log lines that leave the graveyard alone


def _has_island(g, player):
    return E.controls_basic_type(g, player, "Island")


def _island_discards(g, player):
    """Islands the opponent has been seen discarding to hand size.

    Discards are face up, so this is public. Reads the log since the last call;
    a discard's cards are the graveyard's tail while nothing after it in the log
    has touched the graveyard, and are skipped otherwise. The log names players,
    so two seats with one name leave no way to tell whose discard a line is.
    """
    if g.players[player].name == g.players[E._OTHER[player]].name:
        return 0
    memo = g.__dict__.setdefault("_v132_island_discards", {})
    start, count = memo.get(player, (0, 0))
    log = g.log
    if start > len(log):
        start, count = 0, 0
    prefix = g.players[E._OTHER[player]].name + " discards "
    for k in range(start, len(log)):
        line = log[k]
        if line.startswith(prefix) and all(
                any(q in later for q in _QUIET) for later in log[k + 1:]):
            n = int(line[len(prefix):].rstrip("."))
            count += sum(g.objects[i].name in _ISLANDS for i in g.graveyard[-n:])
    memo[player] = (len(log), count)
    return count


def _open_island(g, player):
    """Whether playing an Island, and so letting opposing fish attack, is safe."""
    if _has_island(g, player):
        return True
    opp = E._OTHER[player]
    fish = len(base._creatures(g, opp))
    # A player who discards Islands rather than playing them keeps no fish:
    # Dandan is sacrificed by a controller without an Island.
    if not fish and not _has_island(g, opp) and _island_discards(g, player):
        return True
    # Late, the library runs out before fish (those out plus one more) can
    # deal our life. Below four cards, refills and Lapsed spells often
    # prolong the game past that count.
    library = len(g.library)
    return 4 <= library <= 8 and 4 * (fish + 1) * ((library + 1) // 2) < g.players[player].life


def _land_drop(g, player, hand):
    land = control._land_drop(g, player, hand)
    if land or not _open_island(g, player):
        return land
    return next((hand[name][0] for name in _ISLANDS if hand.get(name)), None)


def _choose_action(g, player):
    _island_discards(g, player)     # keep the log cursor current
    if (not g.stack and g.active_player == player and g.current_step in E._MAIN_STEPS
            and not g.players[player].land_played_this_turn):
        land = _land_drop(g, player, base._hand_by_name(g, player))
        if land:
            return ("land", land)
    return control._choose_action(g, player)


_PENDING_HANDLERS = control._PENDING_HANDLERS


def resolve_pending(g):
    for _ in range(25):
        p = g.pending
        if p is None:
            return
        seat = g.players[p.player]
        if not seat.is_ai or seat.ai_profile != "heuristic_1_3_2":
            return
        handler = _PENDING_HANDLERS.get(p.type)
        if handler is None:
            return
        handler(g, p.player, p.context)
        if g.pending is p:
            return


def take_priority(g, player):
    budget = getattr(g, "_ai_actions", None)
    if not budget or budget[0] != g.turn_number:
        budget = g._ai_actions = [g.turn_number, 0]
    budget[1] += 1
    if budget[1] > base._MAX_ACTIONS_PER_TURN:
        E.pass_priority(g, player)
    else:
        base._execute(g, player, _choose_action(g, player))
