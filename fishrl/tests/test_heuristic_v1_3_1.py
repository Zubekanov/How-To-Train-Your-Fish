"""Tactical regressions for heuristic v1.3.1 islandless, runnable with stdlib unittest."""
import unittest
from unittest.mock import patch

from fishrl.forgetful_fish import ai_v1_3_1 as bot, engine
from fishrl.forgetful_fish.cards import load_decklist
from fishrl.forgetful_fish.state import new_game


class TacticalDecisions(unittest.TestCase):
    def setUp(self):
        self.game = new_game(load_decklist(), seed=0)
        self.game.active_player = "p2"
        self.game.current_step = "upkeep"

    def move(self, name, zone, seat="p1"):
        g = self.game
        slot = next(s for s in g.library if g.objects[s.instance_id].name == name)
        g.library.remove(slot)
        iid = slot.instance_id
        getattr(g.players[seat], zone).append(iid)
        if zone == "battlefield":
            g.objects[iid].controller = seat
        return iid

    def test_predict_cast_and_name_at_two_cards(self):
        g = self.game
        for _ in range(2):
            self.move("Island", "battlefield")
        predict = self.move("Predict", "hand")
        del g.library[2:]
        g.library[0].known_by["p1"] = True
        top = g.objects[g.library[0].instance_id].name
        self.assertEqual(bot._choose_action(g, "p1"), ("cast", predict, None, None))
        self.assertNotEqual(bot._predict_name(g, "p1", list(bot._deck_counts())), top)

    def test_unknown_predict_counts_ignore_opponent_private_hand(self):
        g = self.game
        hidden = self.move("Mind Bend", "hand", "p2")
        initial = bot._unknown_counts(g, "p1")
        slot = g.library[0]
        slot.instance_id, g.players["p2"].hand[0] = hidden, slot.instance_id
        self.assertEqual(initial, bot._unknown_counts(g, "p1"))

    def test_declines_islands_and_develops_other_blue_lands(self):
        g = self.game
        g.active_player = "p1"
        g.current_step = "main1"
        self.move("Island", "hand")
        self.move("Mystic Sanctuary", "hand")
        self.assertEqual(bot._choose_action(g, "p1"), ("pass",))
        sandbar = self.move("Lonely Sandbar", "hand")
        self.assertEqual(bot._choose_action(g, "p1"), ("land", sandbar))

    def test_metamorphose_does_not_break_the_island_lock(self):
        g = self.game
        island = self.move("Mystic Sanctuary", "hand")
        fish = self.move("Dandân", "hand")
        with patch.object(engine, "complete_put_from_hand") as finish:
            bot._put_from_hand(g, "p1", {"eligible": [island, fish]})
            finish.assert_called_once_with(g, "p1", None)

    def test_plans_two_spells_before_the_draw_and_respects_mana(self):
        g = self.game
        self.move("Vision Charm", "hand")
        self.move("Vision Charm", "hand")
        self.move("Temple of Epiphany", "battlefield")
        del g.library[8:]
        self.assertEqual(bot._choose_action(g, "p1"), ("pass",))
        # Grant a second blue mana independently of the shuffled top eight.
        g.players["p1"].mana_pool["U"] = 1
        action = bot._choose_action(g, "p1")
        self.assertEqual(action[0], "cast")
        self.assertEqual(g.objects[action[1]].name, "Vision Charm")
        self.assertEqual(action[2], "mill")

    def test_three_card_predict_kill_and_empty_library_refill(self):
        g = self.game
        for _ in range(2):
            self.move("Halimar Depths", "battlefield")
        self.move("Metamorphose", "hand")
        predict = self.move("Predict", "hand")
        target = self.move("Island", "battlefield", "p2")
        del g.library[3:]
        g.library[0].known_by["p1"] = True
        self.assertEqual(bot._choose_action(g, "p1"), ("cast", predict, None, None))
        g.library.clear()
        g.active_player = "p1"
        action = bot._choose_action(g, "p1")
        self.assertEqual(g.objects[action[1]].name, "Metamorphose")
        self.assertEqual(action[3], target)

    def test_lethal_through_tapped_fish(self):
        g = self.game
        fish = self.move("Dandân", "battlefield")
        for _ in range(2):
            iid = self.move("Dandân", "battlefield", "p2")
            g.objects[iid].tapped = True
        g.players["p2"].life = 4
        self.assertEqual(bot.choose_attackers(g, "p1", [fish]), [fish])

    def test_fact_or_fiction_partition(self):
        g = self.game
        cards = [s.instance_id for s in g.library[:5]]
        score = bot._score_piles(g, "p1", "p2", cards)
        with patch.object(engine, "complete_fof_split") as finish:
            bot._split(g, "p1", {"caster": "p2", "revealed": cards})
        _, _, a, b = finish.call_args.args
        self.assertCountEqual(a + b, cards)
        actual = max(score(a, b), score(b, a))
        for mask in range(32):
            left = [c for i, c in enumerate(cards) if mask & (1 << i)]
            right = [c for c in cards if c not in left]
            self.assertLessEqual(actual, max(score(left, right), score(right, left)))


if __name__ == "__main__":
    unittest.main()
