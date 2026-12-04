"""Heuristic v1.3.1 islandless (profile "heuristic_1_3_1"): deckout control that
never plays an Island, so neither player's Dandan can attack."""
from collections import Counter
from functools import lru_cache

from . import ai_v1_3 as base
from . import engine as E
from .cards import load_decklist
from .state import _is_land
from .ai_v1_3 import (
    _best_land_to_tap, choose_blocks, choose_trigger_target,
)


@lru_cache(maxsize=1)
def _deck_counts():
    counts = Counter()
    for card in load_decklist():
        counts[card["name"]] += card["qty"]
    return counts


def _unknown_counts(g, player):
    """Copies potentially in an unknown slot, from the printed list and visible cards."""
    visible = set(g.graveyard + g.exile + g.players[player].hand)
    for seat in g.players.values():
        visible.update(seat.battlefield)
    visible.update(i for i in g.players[E._OTHER[player]].hand if player in g.objects[i].known_by)
    visible.update(slot.instance_id for slot in g.library if slot.known_by.get(player))
    visible.update(s.source_instance_id for s in g.stack)
    if g.pending:
        visible.add(g.pending.context.get("resolving"))
    return _deck_counts() - Counter(g.objects[i].name for i in visible if i in g.objects)


def _predict_name(g, player, names):
    top = base._known_top(g, player)
    # Two cards: a hit is fatal. Three: prefer the outcome that leaves the
    # opponent drawing empty, assuming uninterrupted alternating natural draws.
    miss = len(g.library) == 2 or (
        len(g.library) == 3 and base._natural_next_drawer(g, player) == player
        and not g.stack
    )
    if top is not None:
        if miss:
            return next(name for name in names if name != top.name)
        return top.name
    counts = _unknown_counts(g, player)
    return (min if miss else max)(names, key=lambda name: counts[name])


def _name_card(g, player, ctx):
    E.complete_name_card(g, player, _predict_name(g, player, ctx["names"]))


def _score_piles(g, viewer, caster, cards):
    """Build a pile scorer using only board state and cards visible to the viewer."""
    visible_lands = sum(_is_land(g.objects[i].type_line) for i in g.players[caster].hand
                        if viewer == caster or viewer in g.objects[i].known_by)
    starting_lands = base._lands_in_play(g, caster) + visible_lands
    # The baseline values Predict using its caster's top-card knowledge.
    # When splitting for the other seat, use the blind value.
    values = {i: (6 if caster != viewer and g.objects[i].name == "Predict"
                  else base.card_value(g, caster, i)) for i in cards}
    land_values = (9, 9, 9, 6, 3, 1)

    def score(pile, other):
        lands = starting_lands
        value = 0
        for i in pile:
            card = g.objects[i]
            if _is_land(card.type_line):
                value += land_values[min(lands, 5)]
                if card.name in ("Lonely Sandbar", "The Surgical Bay"):
                    value += 3
                lands += 1
            else:
                value += values[i]
        # Each binned Knowledge improves every copy in the kept pile.
        kept = sum(g.objects[i].name == "Accumulated Knowledge" for i in pile)
        binned = sum(g.objects[i].name == "Accumulated Knowledge" for i in other)
        return value + 3 * kept * binned

    return score


def _split(g, player, ctx):
    cards = ctx["revealed"]
    caster = ctx["caster"]
    score = _score_piles(g, player, caster, cards)
    best_key = None
    best = ([], [])
    # At most 16 unordered partitions of five cards. Fix the first card in
    # pile A to avoid evaluating both orientations.
    for mask in range(1, 1 << len(cards), 2):
        a = [i for n, i in enumerate(cards) if mask & (1 << n)]
        b = [i for n, i in enumerate(cards) if not mask & (1 << n)]
        va = score(a, b)
        vb = score(b, a)
        key = (max(va, vb), abs(va - vb))
        if best_key is None or key < best_key:
            best_key, best = key, (a, b)
    E.complete_fof_split(g, player, *best)


# All five produce blue without having the Island subtype. Mystic Sanctuary
# produces blue too, but playing it makes the opponent's entire board live.
_MANA_LANDS = ("Halimar Depths", "Temple of Epiphany", "Svyelunite Temple",
               "The Surgical Bay", "Lonely Sandbar")
_VALUE = {"Memory Lapse": 14, "Fact or Fiction": 18, "Vision Charm": 17,
          "Accumulated Knowledge": 11, "Brainstorm": 10, "Ponder": 10,
          "Predict": 9, "Metamorphose": 12, "Day's Undoing": 3,
          "Mystical Tutor": 12, "Crystal Spray": 6}


def card_value(g, player, iid):
    name = g.objects[iid].name
    if name in ("Lonely Sandbar", "The Surgical Bay"):
        return 13
    if name in _MANA_LANDS:
        return 18 if base._lands_in_play(g, player) < 4 else 4
    return _VALUE.get(name, 0)


def choose_discards(g, player, excess):
    return sorted(g.players[player].hand, key=lambda i: card_value(g, player, i))[:excess]


def _bottom(g, player, ctx):
    E.bottom_cards(g, player, choose_discards(g, player, ctx["count"]))


def _discard(g, player, ctx):
    E.discard_to_hand_size(g, player, choose_discards(g, player, ctx["count"]))


def _mulligan(g, player, ctx):
    has_mana = any(c.name in _MANA_LANDS for c in base._hand_cards(g, player))
    keep = has_mana or g.players[player].mulligans >= 2
    E.mulligan_decision(g, player, "keep" if keep else "mulligan")


def _land_drop(g, player, hand):
    for name in _MANA_LANDS:
        if hand.get(name) and (name != "Lonely Sandbar" or base._lands_in_play(g, player) < 5):
            return hand[name][0]
    return None


def _put_from_hand(g, player, ctx):
    eligible = ctx["eligible"]
    pick = next((i for name in _MANA_LANDS for i in eligible if g.objects[i].name == name), None)
    E.complete_put_from_hand(g, player, pick)


def _reorder(g, player, ctx):
    cards = [c["instance_id"] for c in ctx["cards"]]
    ranked = sorted(cards, key=lambda i: card_value(g, player, i))
    # Ponder takes the first card immediately. A main-phase Halimar Depths
    # gives the opponent first draw. Re-evaluate after intervening actions.
    ours = bool(ctx.get("draw_after"))
    order = []
    while ranked:
        order.append(ranked.pop() if ours else ranked.pop(0))
        ours = not ours
    shuffle = ctx.get("allow_shuffle", False) and all(card_value(g, player, i) < 6 for i in cards)
    E.complete_reorder(g, player, order, shuffle=shuffle)


def _putback(g, player, ctx):
    cards = choose_discards(g, player, ctx["slots"])
    if base._natural_next_drawer(g, player) == player and not base._opp_pending_stack_draws(g, player):
        cards.reverse()
    E.complete_putback(g, player, cards)


def _choose_pile(g, player, ctx):
    a, b = ctx["pile1_ids"], ctx["pile2_ids"]
    value_a = sum(card_value(g, player, i) for i in a)
    value_b = sum(card_value(g, player, i) for i in b)
    E.complete_fof_choose(g, player, 1 if value_a >= value_b else 2)


def _tutor(g, player, ctx):
    choices = ("Fact or Fiction", "Vision Charm", "Memory Lapse", "Accumulated Knowledge")
    if len(g.library) <= 8:
        choices = ("Vision Charm", "Fact or Fiction", "Memory Lapse")
    pick = next((i for name in choices for i in ctx["eligible"] if g.objects[i].name == name), None)
    E.complete_library_search(g, player, pick)


def _scry(g, player, ctx):
    cards = [c["instance_id"] for c in ctx["cards"]]
    ours = base._natural_next_drawer(g, player) == player
    keep = [i for i in cards if (card_value(g, player, i) > 6) == ours]
    E.complete_scry(g, player, keep, [i for i in cards if i not in keep])


_PENDING_HANDLERS = {
    **base._PENDING_HANDLERS, "name_card": _name_card, "fof_split": _split,
    "fof_choose": _choose_pile, "bottom": _bottom, "mulligan": _mulligan,
    "discard": _discard, "reorder": _reorder, "putback": _putback,
    "search_library": _tutor, "scry": _scry, "put_from_hand": _put_from_hand,
}


def _finish_action(g, player, hand):
    """Find a payable sequence emptying the library before the opponent draws.

    Plan with the cards already in hand. Execute only the first action, since
    each response, mill or draw can change the continuation.
    """
    library = len(g.library)
    pool = base._mana_view(g, player)
    mana = sum(pool.values())
    blue = pool.get("U", 0)
    if not blue or library > 4 * mana:
        return None
    ak = 1 + sum(g.objects[i].name == "Accumulated Knowledge" for i in g.graveyard)
    # name, mana cost (all require one blue), guaranteed library shrink
    options = (("Fact or Fiction", 4, 5), ("Vision Charm", 1, 4),
               ("Accumulated Knowledge", 2, ak), ("Lonely Sandbar", 1, 1),
               ("Predict", 2, 2), ("Brainstorm", 1, 1))
    counts = tuple(len(hand.get(name, ())) for name, _, _ in options)
    capacity = sum(n * drain for n, (_, _, drain) in zip(counts, options))
    copies = len(hand.get("Accumulated Knowledge", ()))
    capacity += copies * (copies - 1) // 2
    if library == 3 and hand.get("Predict") and base._known_top(g, player):
        capacity += 1
    if capacity < library:
        return None
    can_miss = None

    @lru_cache(maxsize=None)
    def first_step(size, remaining, available, blue_left):
        nonlocal can_miss
        if not blue_left:
            return None
        for j, (name, cost, drain) in enumerate(options):
            if not remaining[j] or cost > available:
                continue
            # Brainstorm draws three before returning two. Predict mills one
            # before drawing. AK gains another draw per prior copy resolved.
            if name == "Accumulated Knowledge":
                drain += counts[j] - remaining[j]
            if name == "Brainstorm" and size < 3:
                continue
            if name == "Accumulated Knowledge" and drain > size:
                continue
            if name == "Predict":
                if size < 2:
                    continue
                if size == 2:
                    if can_miss is None:
                        can_miss = bool(_deck_counts().keys() - _unknown_counts(g, player).keys())
                    if not can_miss and not (size == library and base._known_top(g, player)):
                        continue
                if size == library == 3 and base._known_top(g, player):
                    drain = 3
            if drain >= size:
                return j
            rest = remaining[:j] + (remaining[j] - 1,) + remaining[j + 1:]
            if first_step(size - drain, rest, available - cost, blue_left - 1) is not None:
                return j
        return None

    j = first_step(library, counts, mana, blue)
    if j is None:
        return None
    name = options[j][0]
    iid = hand[name][0]
    if name == "Lonely Sandbar":
        return ("cycle", iid)
    return ("cast", iid, "mill" if name == "Vision Charm" else None, None)


def _response(g, player, hand):
    top = g.stack[-1]
    if top.controller == player:
        return ("pass",)
    kill = base._stack_kill_response(g, player)
    if kill:
        return kill
    obj = g.objects.get(top.source_instance_id)
    if top.kind == "spell" and obj and hand.get("Memory Lapse"):
        critical = obj.name in ("Fact or Fiction", "Day's Undoing", "Memory Lapse")
        if (critical or (len(g.library) <= 8 and obj.name not in ("Dandân", "Mind Bend"))):
            if base._affordable(g, player, "{1}{U}"):
                return ("cast", hand["Memory Lapse"][0], None, top.source_instance_id)
    return ("pass",)


def _choose_action(g, player):
    hand = base._hand_by_name(g, player)
    if g.stack:
        return _response(g, player, hand)
    ours = g.active_player == player
    main = ours and g.current_step in E._MAIN_STEPS
    if main and not g.players[player].land_played_this_turn:
        land = _land_drop(g, player, hand)
        if land:
            return ("land", land)
    library = len(g.library)
    if library == 0:
        return base._survival_refill_action(g, player) or ("pass",)
    if main or (not ours and g.current_step == "upkeep"):
        finish = _finish_action(g, player, hand)
        if finish:
            return finish
    if main and library >= 15 and hand.get("Ponder") and base._affordable(g, player, "{U}"):
        return ("cast", hand["Ponder"][0], None, None)
    if not ours and g.current_step == "end":
        if library <= 10:
            return base._losing_parity_flip(g, player) or ("pass",)
        if library >= 12:
            for name in ("Fact or Fiction", "Accumulated Knowledge", "Brainstorm", "Predict", "Mystical Tutor"):
                if not hand.get(name):
                    continue
                if (name == "Accumulated Knowledge" and len(hand[name]) == 1
                        and not any(g.objects[i].name == name for i in g.graveyard)):
                    continue
                iid = hand[name][0]
                if base._affordable(g, player, g.objects[iid].mana_cost):
                    return ("cast", iid, None, None)
    return ("pass",)


def resolve_pending(g):
    for _ in range(25):
        p = g.pending
        if p is None:
            return
        seat = g.players[p.player]
        if not seat.is_ai or seat.ai_profile != "heuristic_1_3_1":
            return
        handler = _PENDING_HANDLERS.get(p.type)
        if handler is None:
            return
        handler(g, p.player, p.context)
        if g.pending is p:
            return


def choose_attackers(g, player, eligible):
    opp = E._OTHER[player]
    blockers = len(E._eligible_blockers(g, opp))
    # Even when outnumbered, tapped creatures cannot prevent lethal.
    if 4 * (len(eligible) - blockers) >= g.players[opp].life:
        return eligible
    return base.choose_attackers(g, player, eligible)


def take_priority(g, player):
    budget = getattr(g, "_ai_actions", None)
    if not budget or budget[0] != g.turn_number:
        budget = g._ai_actions = [g.turn_number, 0]
    budget[1] += 1
    if budget[1] > base._MAX_ACTIONS_PER_TURN:
        E.pass_priority(g, player)
    else:
        base._execute(g, player, _choose_action(g, player))
