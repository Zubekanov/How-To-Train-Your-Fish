"""Heuristic v1.3.2 islandless (profile "heuristic_1_3_2"): v1.3.1 deckout control,
which also plays its Islands once they cannot let opposing fish win: against an
opponent publicly seen to be islandless, or in the last few draws of the library.
Once both players control an Island, it plays combat until the last few draws:
v1.4's game while more than twenty library cards remain, v1.3's below."""
from . import ai_v1_3 as base
from . import ai_v1_3_1 as control
from . import ai_v1_4 as v14
from . import engine as E
from .ai_v1_3 import choose_blocks, choose_trigger_target
from .ai_v1_3_1 import card_value, choose_attackers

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


_LAST_DRAWS = 8     # library size from which the deck count decides the game
_V14_LIBRARY = 20   # above this, combat follows v1.4's distilled play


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
    return 4 <= library <= _LAST_DRAWS and 4 * (fish + 1) * ((library + 1) // 2) < g.players[player].life


def _land_drop(g, player, hand):
    land = control._land_drop(g, player, hand)
    if land or not _open_island(g, player):
        return land
    return next((hand[name][0] for name in _ISLANDS if hand.get(name)), None)


def _combat_live(g, player):
    """Both players control an Island, so fish on either side can attack.

    In the last few draws the library count decides the game, as it does for
    the late opening rule, and v1.3.1's control plays on.
    """
    return (len(g.library) > _LAST_DRAWS
            and _has_island(g, player) and _has_island(g, E._OTHER[player]))


def _combat_action(g, player):
    """v1.4's action (v1.3's from twenty library cards down), plus v1.3.1's
    library finish, upkeep removal, a fish held back from a counter fight, and
    an idle Brainstorm."""
    opp = E._OTHER[player]
    hand = base._hand_by_name(g, player)
    main = g.active_player == player and g.current_step in E._MAIN_STEPS and not g.stack
    if (not g.stack and (main or (g.active_player == opp and g.current_step == "upkeep"))
            and (not base._untapped_lands(g, opp) or not base._opp_theft_ready(g, player))):
        finish = control._finish_action(g, player, hand)
        if finish:
            return finish
    # A Lapsed upkeep removal returns on our draw. A bounced fish
    # becomes our draw unless the other player can take it first.
    if not g.stack and g.active_player == player and g.current_step == "upkeep":
        removal = base._removal_action(g, player, hand)
        if removal:
            return removal
    v14_turn = len(g.library) > _V14_LIBRARY
    action = v14._standard_choose_action(g, player) if v14_turn else base._choose_action(g, player)
    if (main and action[0] == "cast" and g.objects[action[1]].name == "Dandân"
            and hand.get("Memory Lapse") and not base._creatures(g, opp)
            and not base._creatures(g, player) and not base._opp_counter_dead(g, player)
            and sum(base._mana_view(g, player).values()) < 4):
        # A countered fish goes on top for the opponent. Wait until we
        # can pay for the counter fight on an otherwise empty board.
        return ("pass",)
    if (main and action == ("pass",) and len(g.library) > 12 and hand.get("Brainstorm")
            and base._affordable(g, player, "{U}")
            and (len(g.library) > 40 or base._opp_counter_dead(g, player))):
        return ("cast", hand["Brainstorm"][0], None, None)
    return action


def _choose_action(g, player):
    _island_discards(g, player)     # keep the log cursor current
    if _combat_live(g, player):
        return _combat_action(g, player)
    if (not g.stack and g.active_player == player and g.current_step in E._MAIN_STEPS
            and not g.players[player].land_played_this_turn):
        land = _land_drop(g, player, base._hand_by_name(g, player))
        if land:
            return ("land", land)
    return control._choose_action(g, player)


# In combat, discards follow v1.3 and pending decisions follow the game in
# play (v1.4's or v1.3's); otherwise both follow v1.3.1.
def choose_discards(g, player, excess):
    if _combat_live(g, player):
        return base.choose_discards(g, player, excess)
    return control.choose_discards(g, player, excess)


def _by_board(key):
    def decide(g, player, ctx):
        if not _combat_live(g, player):
            table = control._PENDING_HANDLERS
        elif len(g.library) > _V14_LIBRARY:
            table = v14._STD_HANDLERS
        else:
            table = base._PENDING_HANDLERS
        return table[key](g, player, ctx)
    return decide


_PENDING_HANDLERS = {key: _by_board(key) for key in control._PENDING_HANDLERS}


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
