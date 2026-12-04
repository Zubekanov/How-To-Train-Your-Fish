"""Decision tests for heuristic v1.3.2 islandless, using the same card objects and action hooks as live matches."""
import unittest

from fishrl.forgetful_fish import ai_v1_3_2 as bot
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

    def test_same_hand_changes_land_decision_with_public_board(self):
        island = self.move("Island", "hand", "p1")
        self.move("Lonely Sandbar", "battlefield", "p2")
        self.move("Halimar Depths", "battlefield", "p2")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("land", island))
        self.move("Island", "battlefield", "p2")
        self.move("Dandân", "battlefield", "p2")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))

    def test_deploy_one_fish_with_counter_mana_up(self):
        fish = self.move("Dandân", "hand", "p1")
        self.move("Memory Lapse", "hand", "p1")
        for _ in range(4):
            self.move("Island", "battlefield", "p1")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("cast", fish, None, None))
        self.move("Dandân", "battlefield", "p1")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("pass",))

    def test_both_islands_combat_has_a_real_blocker(self):
        for seat in ("p1", "p2"):
            self.move("Island", "battlefield", seat)
        self.move("Halimar Depths", "battlefield", "p1")
        self.move("Dandân", "battlefield", "p2")
        fish = self.move("Dandân", "hand", "p1")
        self.assertEqual(bot._choose_action(self.g, "p1"), ("cast", fish, None, None))

    def test_unseen_top_hand_swap_and_profile_do_not_change_action(self):
        opponent = self.g.players["p2"]
        self.move("Island", "hand", "p1")
        self.move("Fact or Fiction", "hand", "p2")
        self.move("Temple of Epiphany", "battlefield", "p2")
        self.move("The Surgical Bay", "battlefield", "p2")
        action = bot._choose_action(self.g, "p1")
        slot = self.g.library[0]
        opponent.hand[0], slot.instance_id = slot.instance_id, opponent.hand[0]
        opponent.ai_profile = "heuristic_1_3_1"
        self.assertEqual(bot._choose_action(self.g, "p1"), action)


if __name__ == "__main__":
    unittest.main()
