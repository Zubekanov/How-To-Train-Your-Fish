"""Decision tests for heuristic v1.3.2 islandless, using the same card objects and action hooks as live matches."""
import sys
import unittest
from unittest import mock

from fishrl.forgetful_fish import ai_v1_3, ai_v1_3_1, ai_v1_3_2 as bot, ai_v1_4, engine
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.forgetful_fish.state import new_game


class IslandlessV132Decisions(unittest.TestCase):
    def setUp(self):
        self.g = new_game(load_decklist(), seed=121)
        self.g.active_player = "p1"
        self.g.current_step = "main1"

    def move(self, name, zone, seat):
        g = self.g
        slot = next(s for s in g.library if g.objects[s.instance_id].name == name)
        g.library.remove(slot)
        iid = slot.instance_id
        getattr(g.players[seat], zone).append(iid)
        if zone == "battlefield":
            g.objects[iid].controller = seat
        return iid

    def opponent_discards(self, name):
        g = self.g
        iid = self.move(name, "hand", "p2")
        g.players["p2"].hand.remove(iid)
        g.graveyard.append(iid)
        g.log.append(f"{g.players['p2'].name} discards 1.")
        g.log.append(f"Turn 3: {g.players['p1'].name}.")

    def test_withholds_island_by_default(self):
        self.move("Island", "hand", "p1")
        self.move("Lonely Sandbar", "battlefield", "p2")
        self.move("Halimar Depths", "battlefield", "p2")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))

    def test_plays_island_once_opponent_discards_one(self):
        island = self.move("Island", "hand", "p1")
        self.move("Lonely Sandbar", "battlefield", "p2")
        self.opponent_discards("Island")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("land", island))

    def test_discarded_non_island_or_later_graveyard_move_is_no_tell(self):
        self.move("Island", "hand", "p1")
        self.opponent_discards("Ponder")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))
        g = self.g
        iid = self.move("Island", "hand", "p2")
        g.players["p2"].hand.remove(iid)
        g.graveyard.append(iid)
        g.log.append(f"{g.players['p2'].name} discards 1.")
        g.log.append(f"{g.players['p1'].name} casts Predict.")
        self.assertEqual(bot._choose_action(g, "p1"), ("pass",))

    def test_a_discard_is_no_tell_when_both_seats_share_a_name(self):
        self.move("Island", "hand", "p1")
        self.g.players["p1"].name = self.g.players["p2"].name
        self.opponent_discards("Island")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))

    def test_tell_ignored_while_opponent_has_island_or_fish(self):
        self.move("Island", "hand", "p1")
        self.opponent_discards("Island")
        self.move("Island", "battlefield", "p2")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))

    def test_mana_land_before_island(self):
        self.move("Island", "hand", "p1")
        depths = self.move("Halimar Depths", "hand", "p1")
        self.opponent_discards("Island")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("land", depths))

    def test_late_island_only_when_fish_cannot_race_the_library(self):
        g = self.g
        island = self.move("Island", "hand", "p1")
        for seat in ("p1", "p2"):
            self.move("Island", "hand", seat)
        del g.library[8:]
        self.assertEqual(bot._choose_action(g, "p1"), ("land", island))
        del g.library[3:]
        self.assertEqual(bot._choose_action(g, "p1"), ("pass",))

    def test_late_island_withheld_against_enough_fish(self):
        g = self.g
        self.move("Island", "hand", "p1")
        self.move("Island", "battlefield", "p2")
        self.move("Dandân", "battlefield", "p2")
        del g.library[6:]
        self.assertEqual(bot._choose_action(g, "p1"), ("pass",))

    def test_unseen_cards_and_profile_do_not_change_action(self):
        opponent = self.g.players["p2"]
        self.move("Island", "hand", "p1")
        self.move("Fact or Fiction", "hand", "p2")
        self.move("Temple of Epiphany", "battlefield", "p2")
        action = bot._choose_action(self.g, "p1")
        slot = self.g.library[0]
        opponent.hand[0], slot.instance_id = slot.instance_id, opponent.hand[0]
        opponent.ai_profile = "heuristic_1_3_1"
        self.assertEqual(bot._choose_action(self.g, "p1"), action)

    def test_casts_fish_once_both_players_control_islands(self):
        self.move("Island", "battlefield", "p1")
        self.move("Island", "battlefield", "p1")
        fish = self.move("Dandân", "hand", "p1")
        self.assertEqual(ai_v1_3_1._choose_action(self.g, "p1"), ("pass",))
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))
        self.move("Island", "battlefield", "p2")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("cast", fish, None, None))

    def test_keeps_fish_in_discards_once_both_players_control_islands(self):
        self.move("Island", "battlefield", "p1")
        fish = self.move("Dandân", "hand", "p1")
        ponder = self.move("Ponder", "hand", "p1")
        self.assertEqual(bot.choose_discards(self.g, "p1", 1), [fish])
        self.move("Island", "battlefield", "p2")
        self.assertEqual(bot.choose_discards(self.g, "p1", 1), [ponder])

    SENTINEL = ("cast", "sentinel", None, None)

    def assert_regime(self, combat):
        """v1.3.1's actions and discards (control), or v1.3's (combat)."""
        g = self.g
        with mock.patch.object(ai_v1_3_1, "_choose_action", return_value=self.SENTINEL):
            action = bot._choose_action(g, "p1")
        if combat:
            self.assertNotEqual(action, self.SENTINEL)
            self.assertEqual(bot.choose_discards(g, "p1", 1), [self.ponder])
        else:
            self.assertEqual(action, self.SENTINEL)
            self.assertEqual(bot.choose_discards(g, "p1", 1), [self.fish])

    def late_board(self):
        g = self.g
        self.fish = self.move("Dandân", "hand", "p1")
        self.ponder = self.move("Ponder", "hand", "p1")
        self.full = list(g.library)
        g.players["p1"].land_played_this_turn = True

    def play_island(self, island):
        g = self.g
        g.players["p1"].hand.remove(island)
        g.players["p1"].battlefield.append(island)
        g.objects[island].controller = "p1"
        g.players["p1"].land_played_this_turn = True

    def test_control_plays_on_when_combat_starts_in_the_last_draws(self):
        # We open first; the opponent's Island arrives with eight cards left.
        g = self.g
        self.move("Island", "battlefield", "p1")
        self.late_board()
        self.assert_regime(combat=False)
        self.move("Island", "battlefield", "p2")
        del g.library[9:]
        self.assert_regime(combat=True)
        del g.library[8:]
        self.assert_regime(combat=False)

    def test_combat_returns_once_a_refill_makes_the_library_long(self):
        g = self.g
        self.move("Island", "battlefield", "p2")
        island = self.move("Island", "hand", "p1")
        self.late_board()
        g.players["p1"].land_played_this_turn = False
        del g.library[8:]
        self.assertEqual(bot._choose_action(g, "p1"), ("land", island))
        self.play_island(island)
        self.assert_regime(combat=False)
        g.library[:] = self.full      # Day's Undoing shuffles the cards back
        self.assert_regime(combat=True)

    def test_an_unplayed_land_choice_leaves_no_trace(self):
        g = self.g
        self.move("Island", "battlefield", "p2")
        island = self.move("Island", "hand", "p1")
        self.late_board()
        g.players["p1"].land_played_this_turn = False
        del g.library[8:]
        self.assertEqual(bot._choose_action(g, "p1"), ("land", island))
        # The drop does not happen; the regime is read from the board alone.
        g.library[:] = self.full
        self.play_island(island)
        self.assert_regime(combat=True)
        self.assertEqual({k for k in g.__dict__ if k.startswith("_v132")} - {"_v132_island_discards"}, set())

    def test_combat_follows_v1_4_while_the_library_is_long(self):
        g = self.g
        self.move("Island", "battlefield", "p1")
        self.move("Island", "battlefield", "p2")
        g.players["p1"].land_played_this_turn = True
        with mock.patch.object(ai_v1_4, "_standard_choose_action", return_value=("v1.4",)), \
                mock.patch.object(ai_v1_3, "_choose_action", return_value=("v1.3",)):
            self.assertEqual(bot._choose_action(g, "p1"), ("v1.4",))
            del g.library[20:]
            self.assertEqual(bot._choose_action(g, "p1"), ("v1.3",))

    def test_pending_decisions_follow_the_board(self):
        calls = []
        v13 = {key: (lambda g, player, ctx, key=key: calls.append(("v1.3", key)))
               for key in ai_v1_3._PENDING_HANDLERS}
        v131 = {key: (lambda g, player, ctx, key=key: calls.append(("v1.3.1", key)))
                for key in ai_v1_3_1._PENDING_HANDLERS}
        self.assertEqual(set(bot._PENDING_HANDLERS), set(ai_v1_3_1._PENDING_HANDLERS))
        v14 = {key: (lambda g, player, ctx, key=key: calls.append(("v1.4", key)))
               for key in ai_v1_4._STD_HANDLERS}
        with mock.patch.dict(ai_v1_3._PENDING_HANDLERS, v13), \
                mock.patch.dict(ai_v1_3_1._PENDING_HANDLERS, v131), \
                mock.patch.dict(ai_v1_4._STD_HANDLERS, v14):
            self.move("Island", "battlefield", "p1")
            bot._PENDING_HANDLERS["scry"](self.g, "p1", {})
            self.move("Island", "battlefield", "p2")
            bot._PENDING_HANDLERS["scry"](self.g, "p1", {})
            del self.g.library[20:]
            bot._PENDING_HANDLERS["scry"](self.g, "p1", {})
        self.assertEqual(calls, [("v1.3.1", "scry"), ("v1.4", "scry"), ("v1.3", "scry")])


class IslandlessV132Games(unittest.TestCase):
    def play(self, seed, seat, opponent):
        sys.setrecursionlimit(50_000)
        g = engine.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=seed)
        for pid, player in g.players.items():
            player.is_ai = True
            player.ai_profile = "heuristic_1_3_2" if pid == seat else opponent
        while g.result["status"] == "ongoing":
            if g.pending.type == "priority":
                engine._ai_mod(g, g.pending.player).take_priority(g, g.pending.player)
            else:
                engine._resolve_ai_pending(g)
        return g

    def test_plays_islands_against_v1_3_1(self):
        opened = 0
        for seed in range(3):
            g = self.play(seed, "p1", "heuristic_1_3_1")
            opened += any(g.objects[i].name == "Island" for i in g.players["p1"].battlefield)
        self.assertGreaterEqual(opened, 2)

    def test_combat_start_against_v1_3(self):
        sys.setrecursionlimit(50_000)
        wins = 0
        for seed in range(8):
            for seat in ("p1", "p2"):
                g = engine.new_multiplayer_game(load_decklist(), p1_name="p1", p2_name="p2", seed=seed)
                for pid in g.players:
                    slot = next(s for s in g.library if g.objects[s.instance_id].name == "Island")
                    g.library.remove(slot)
                    g.players[pid].battlefield.append(slot.instance_id)
                    g.objects[slot.instance_id].controller = pid
                for pid, player in g.players.items():
                    player.is_ai = True
                    player.ai_profile = "heuristic_1_3_2" if pid == seat else "heuristic_1_3"
                while g.result["status"] == "ongoing":
                    if g.pending.type == "priority":
                        engine._ai_mod(g, g.pending.player).take_priority(g, g.pending.player)
                    else:
                        engine._resolve_ai_pending(g)
                wins += g.result["winner"] == seat
        self.assertGreaterEqual(wins, 3)


if __name__ == "__main__":
    unittest.main()
