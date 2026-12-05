"""Decision tests for heuristic v1.3.2 islandless, using the same card objects and action hooks as live matches."""
import sys
import unittest

from fishrl.forgetful_fish import ai_v1_3_1, ai_v1_3_2 as bot, engine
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
        self.assertIs(bot._PENDING_HANDLERS, ai_v1_3_1._PENDING_HANDLERS)


if __name__ == "__main__":
    unittest.main()
