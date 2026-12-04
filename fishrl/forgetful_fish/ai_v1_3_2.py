"""Heuristic v1.3.2 islandless (profile "heuristic_1_3_2"): withholds Islands unless
opening one pays, plays v1.3 combat once both players have an Island, and
v1.3.1 deckout control otherwise."""
from . import ai_v1_3 as combat
from . import ai_v1_3_1 as control
from . import engine as E
from .ai_v1_3 import _best_land_to_tap, choose_blocks, choose_trigger_target
from .ai_v1_3_1 import choose_attackers


def _combat_live(g, player):
    return (E.controls_basic_type(g, player, "Island")
            and E.controls_basic_type(g, E._OTHER[player], "Island"))


def _open_island(g, player, hand):
    """Evaluate access to untapped blue against enabling all opposing fish."""
    if E.controls_basic_type(g, player, "Island"):
        return True
    opp = E._OTHER[player]
    threats = combat._creatures(g, opp)
    if threats:
        # Opening gives these fish a combat step. Make an exception when an
        # untapped Island immediately pays for a library-emptying spell.
        mana = sum(combat._mana_view(g, player).values())
        return bool(hand.get("Island") and (
            (0 < len(g.library) <= 4 and mana == 0 and hand.get("Vision Charm"))
            or (0 < len(g.library) <= 5 and mana == 3 and hand.get("Fact or Fiction"))))
    if not E.controls_basic_type(g, opp, "Island") and combat._lands_in_play(g, opp) >= 2:
        return True
    fish = len(hand.get("Dandân", ()))
    short_mana = combat._lands_in_play(g, player) < 2 and not any(
        hand.get(name) for name in control._MANA_LANDS)
    if len(g.library) <= 16:
        return False
    supported = hand.get("Memory Lapse") or hand.get("Crystal Spray") or hand.get("Mind Bend")
    return bool((fish >= 2 and supported) or (fish and short_mana and hand.get("Memory Lapse")))


def _recover_prize(g, player):
    """Draw a known contested spell while it is still on the shared top."""
    top = combat._known_top(g, player)
    if top is None or top.name not in ("Fact or Fiction", "Vision Charm", "Memory Lapse",
                                        "Accumulated Knowledge"):
        return None
    if g.stack and g.stack[-1].controller == player:
        return None
    if combat._opp_drawing_off_top(g, player) or (
            not g.stack and combat._natural_next_drawer(g, player) != player):
        return combat._instant_top_draw(g, player)
    return None


def _choose_action(g, player):
    opp = E._OTHER[player]
    hand = combat._hand_by_name(g, player)
    main = g.active_player == player and g.current_step in E._MAIN_STEPS and not g.stack
    if main and not g.players[player].land_played_this_turn and _open_island(g, player, hand):
        land = combat._choose_land_drop(g, player, hand)
        if land:
            return ("land", land)

    if (not g.stack and g.active_player == player and g.current_step == "upkeep"
            and len(g.library) > 20 and hand.get("Memory Lapse")
            and len(hand.get("Dandân", ())) >= 2 and hand.get("Island")
            and not E.controls_basic_type(g, player, "Island")
            and len(combat._creatures(g, opp)) == 1 and E.controls_basic_type(g, opp, "Island")):
        # Clear the attacker before committing our first Island. In particular
        # Metamorphose here can supply a third fish on our natural draw.
        removal = combat._removal_action(g, player, hand)
        if removal:
            return removal

    if _combat_live(g, player):
        if (not g.stack and (main or (g.active_player == opp and g.current_step == "upkeep"))
                and (not combat._untapped_lands(g, opp) or not combat._opp_theft_ready(g, player))):
            finish = control._finish_action(g, player, hand)
            if finish:
                return finish
        if len(g.library) <= 5 and not g.stack and not main:
            if g.active_player == opp and g.current_step == "end":
                flip = combat._losing_parity_flip(g, player)
                if flip:
                    return flip
        # A Lapsed upkeep removal returns on our draw. A bounced fish
        # becomes our draw unless the other player can take it first.
        if not g.stack and g.active_player == player and g.current_step == "upkeep":
            removal = combat._removal_action(g, player, hand)
            if removal:
                return removal
        action = combat._choose_action(g, player)
        if (main and action[0] == "cast" and g.objects[action[1]].name == "Dandân"
                and hand.get("Memory Lapse") and not combat._creatures(g, opp)
                and not combat._creatures(g, player) and not combat._opp_counter_dead(g, player)
                and sum(combat._mana_view(g, player).values()) < 4):
            # A countered fish goes on top for the opponent. Wait until we
            # can pay for the counter fight on an otherwise empty board.
            return ("pass",)
        if (main and action == ("pass",) and len(g.library) > 12 and hand.get("Brainstorm")
                and combat._affordable(g, player, "{U}")
                and (len(g.library) > 40 or combat._opp_counter_dead(g, player))):
            return ("cast", hand["Brainstorm"][0], None, None)
        return action

    action = control._choose_action(g, player)
    if action != ("pass",):
        return action
    if main and hand.get("Day's Undoing") and combat._affordable(g, player, "{2}{U}"):
        # Refill with a substantial hand deficit, or reset a losing last few
        # draws if neither a finisher nor an instant refill is available.
        short = len(g.library) in (1, 3) and not hand.get("Metamorphose")
        deficit = len(g.players[opp].hand) - len(g.players[player].hand)
        if short or deficit >= 3:
            return ("cast", hand["Day's Undoing"][0], None, None)
    if len(g.library) > 8:
        prize = _recover_prize(g, player)
        if prize:
            return prize
    if (main and hand.get("Dandân") and E.controls_basic_type(g, player, "Island")
            and not combat._creatures(g, player) and combat._affordable(g, player, "{U}{U}")
            and sum(combat._mana_view(g, player).values()) >= 4):
        return ("cast", hand["Dandân"][0], None, None)
    return ("pass",)


def choose_discards(g, player, excess):
    if _combat_live(g, player):
        return combat.choose_discards(g, player, excess)
    return sorted(g.players[player].hand, key=lambda i: card_value(g, player, i))[:excess]


def card_value(g, player, iid):
    if _combat_live(g, player):
        return combat.card_value(g, player, iid)
    if E.controls_basic_type(g, player, "Island"):
        name = g.objects[iid].name
        if name in ("Island", "Mystic Sanctuary") and combat._lands_in_play(g, player) < 5:
            return 12
        if name == "Dandân" and not combat._creatures(g, player):
            return 5
    return control.card_value(g, player, iid)


def _mulligan(g, player, ctx):
    hand = combat._hand_by_name(g, player)
    if _combat_live(g, player) or (_open_island(g, player, hand) and len(hand.get("Island", ())) >= 2):
        return combat._decide_mulligan(g, player, ctx)
    return control._mulligan(g, player, ctx)


def _draw_value(g, player, recipient, iid):
    if _combat_live(g, player):
        if recipient != player and g.objects[iid].name == "Predict":
            # The opponent's private top-card knowledge is unavailable.
            return combat._VALUE["Predict"]
        return combat._draw_desirability(g, recipient, iid)
    return card_value(g, player, iid)


def _allocate(g, player, cards, seats):
    opp = E._OTHER[player]
    ours = {i: _draw_value(g, player, player, i) for i in cards}
    theirs = {i: _draw_value(g, player, opp, i) for i in cards}
    ranked = sorted(cards, key=lambda i: ours[i] + theirs[i], reverse=True)
    n = seats.count(player)
    keeps = sorted(ranked[:n], key=ours.get)
    gifts = sorted(ranked[n:], key=theirs.get, reverse=True)
    return [keeps.pop() if seat == player else gifts.pop() for seat in seats]


def _arrange(g, player, ctx):
    cards = [c["instance_id"] for c in ctx["cards"]]
    seats = combat._draw_assignment(g, player, len(cards), ctx.get("draw_after", 0))
    order = _allocate(g, player, cards, seats)
    shuffle = ctx.get("allow_shuffle", False) and all(
        _draw_value(g, player, player, i) < 5 for i in cards)
    E.complete_reorder(g, player, order, shuffle=shuffle)


def _putback(g, player, ctx):
    cards = choose_discards(g, player, ctx["slots"])
    seats = combat._draw_assignment(g, player, len(cards))
    E.complete_putback(g, player, _allocate(g, player, cards, seats))


def _scry(g, player, ctx):
    cards = [c["instance_id"] for c in ctx["cards"]]
    seats = combat._draw_assignment(g, player, len(cards))
    keep = [i for i, seat in zip(cards, seats)
            if (_draw_value(g, player, seat, i) >= 5) == (seat == player)]
    E.complete_scry(g, player, keep, [i for i in cards if i not in keep])


def _bottom(g, player, ctx):
    E.bottom_cards(g, player, choose_discards(g, player, ctx["count"]))


def _discard(g, player, ctx):
    E.discard_to_hand_size(g, player, choose_discards(g, player, ctx["count"]))


def _choose_pile(g, player, ctx):
    a, b = ctx["pile1_ids"], ctx["pile2_ids"]
    if _combat_live(g, player):
        score = control._score_piles(g, player, player, a + b)
        left, right = score(a, b), score(b, a)
    else:
        left = sum(card_value(g, player, i) for i in a)
        right = sum(card_value(g, player, i) for i in b)
    E.complete_fof_choose(g, player, 1 if left >= right else 2)


def _by_board(key):
    def decide(g, player, ctx):
        module = combat if _combat_live(g, player) else control
        return module._PENDING_HANDLERS[key](g, player, ctx)
    return decide


_PENDING_HANDLERS = {key: _by_board(key) for key in combat._PENDING_HANDLERS}
_PENDING_HANDLERS.update(name_card=control._name_card, fof_split=control._split,
                         fof_choose=_choose_pile, bottom=_bottom, discard=_discard,
                         mulligan=_mulligan, reorder=_arrange, putback=_putback, scry=_scry)


def resolve_pending(g):
    if g.pending is None:
        return
    player = g.pending.player
    for _ in range(25):
        p = g.pending
        if p is None or p.player != player:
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
    if budget[1] > combat._MAX_ACTIONS_PER_TURN:
        E.pass_priority(g, player)
    else:
        combat._execute(g, player, _choose_action(g, player))
