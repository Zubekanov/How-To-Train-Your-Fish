"""Backfill parsing of the opponent mix from journald `[status]` / `[league]` /
`[scenario]` lines, and the float-token edge cases ('nan'/'inf')."""
from fishrl.eval.backfill_stats import parse_evals, parse_league, parse_scenarios, parse_status

_STATUS = (
    "2026-06-22T10:00:00+10:00 [status 68.82h it=12755 (+152, 151.9/h) T=450421] "
    "pi=-0.022 V=0.583 H=0.488 kl=0.0215 guess=0.311 pub=0.630 | "
    "calib priv(acc=0.78,brier=0.15) pub(acc=0.63,brier=0.22) gmae=0.18 | "
    "opp trained=0.92 | WR via eval timer")
_LEAGUE = (
    "2026-06-22T10:00:00+10:00 [league it=12755] games=1216 trained=0.92 "
    "(self=912 past=205 heuristic=89 attacker=5 random=5) | heuristic=0.22(2057)")
# Scenario-curriculum totals for the same window, in both logged formats.
_SCENARIO_NEW = (
    "2026-06-22T10:00:00+10:00 [scenario it=12755] games=304 (survive_lethal=200 "
    "board_presence=104) | wr survive_lethal=0.31(200) board_presence=0.55(104)")
_SCENARIO_OLD = (
    "2026-06-22T10:00:00+10:00 [scenario debug it=12755] games=304 "
    "mix={'board_presence': 104, 'survive_lethal': 200} (judge progress on "
    "vs-heuristic WR, not this)")
# An old line from before the opponent mix was logged at all.
_OLD = (
    "2026-06-01T10:00:00+10:00 [status 1.0h it=10 (+5, 5.0/h) T=100] "
    "pi=-0.02 V=0.5 H=0.5 kl=0.02 guess=0.3 pub=0.6 | "
    "calib priv(acc=0.8,brier=0.1) pub(acc=0.7,brier=0.2) gmae=0.2 | WR via eval timer")
# A blown-up window: the trainer's f-strings print non-finite floats as nan/inf/-inf.
_INF = (
    "2026-06-23T10:00:00+10:00 [status 70.0h it=12900 (+145, 145.0/h) T=460000] "
    "pi=-0.020 V=inf H=0.490 kl=nan guess=0.310 pub=-inf | "
    "calib priv(acc=0.78,brier=0.15) pub(acc=0.63,brier=0.22) gmae=0.18 | "
    "opp trained=0.92 | WR via eval timer")
_EVAL_INF = (
    "2026-06-23T10:00:00+10:00 [eval it=12900 @70.0h n=100 w=6 took=87.8s] "
    "WR frozen@12755=inf random=0.940 attacker=0.750 heuristic=0.070")
# The newest panel format: heuristic v1.1 measured alongside (never the best.pt anchor).
_EVAL_H11 = (
    "2026-07-03T10:00:00+10:00 [eval it=61500 @330.0h n=100 w=6 took=95.0s] "
    "WR frozen@61200=0.510 random=0.960 attacker=0.900 heuristic=0.310 "
    "heuristic11=0.120  *** NEW BEST (heuristic) -> best.pt ***")
# The newest status format: clip fraction + brier gap + the window game telemetry.
_STATUS_V3 = (
    "2026-07-02T10:00:00+10:00 [status 312.0h it=58500 (+180, 180.0/h) T=470000] "
    "pi=-0.020 V=0.583 H=0.488 kl=0.0215 clip=0.08 guess=0.311 pub=0.630 | "
    "calib priv(acc=0.78,brier=0.15) pub(acc=0.63,brier=0.22) gap=0.07 gmae=0.18 | "
    "opp trained=0.92 | games=128 len=38.2 slen=14.1 trunc=0.05 draw=0.01 "
    "fatk_p1=1 fatk_p2=0 seat_p1=0.52 fdec=0.24 | wall collect=0.91 | WR via eval timer")
# The v3-era (bookkeeper + public-critic) status format: no guesser/public tokens,
# one critic calib group plus the parity-aux loss.
_STATUS_ERA3 = (
    "2026-08-18T10:00:00+10:00 [status 2.50h it=1800 (+120, 48.0/h) T=520000] "
    "pi=-0.015 V=0.610 H=0.470 kl=0.0180 clip=0.07 | "
    "calib critic(acc=0.61,brier=0.23) aux=0.693 | "
    "opp trained=0.55 | games=96 len=41.0 slen=13.2 trunc=0.00 draw=0.00 "
    "seat_p1=0.49 fdec=0.22 | wall collect=0.85 | WR via eval timer")
# The 2026-08-29 full-population telemetry era: deckout/turns between draw= and
# seat_p1=, play= after seat_p1=, past=/cf= after opp trained=.
_STATUS_ERA4 = (
    "2026-08-29T10:00:00+10:00 [status 250.0h it=163000 (+130, 520.0/h) T=12000000] "
    "pi=-0.006 V=0.490 H=0.425 kl=0.0130 clip=0.07 | "
    "calib critic(acc=0.72,brier=0.18) aux=0.610 brier/t=0.22/0.18/0.16/0.16 "
    "jump=0.019/0.047 | "
    "opp trained=0.95 past=0.47(3181) cf=1.00 | games=47520 len=335.0 slen=150.0 "
    "trunc=0.00 draw=0.00 deckout=0.31 turns=21.4 seat_p1=0.50 play=0.52 fdec=0.17 | "
    "wall collect=0.14 book=0.07 gns_b=nan | WR via eval timer")


def test_parse_league_shares_sum_to_one():
    s = parse_league([_LEAGUE])[12755]
    assert abs(s["opp_self"] - 912 / 1216) < 1e-9
    assert abs(s["opp_past"] - 205 / 1216) < 1e-9
    assert abs(s["opp_heuristic"] - 89 / 1216) < 1e-9
    assert s["opp_heuristic11"] is None              # pre-split line: v1.1 didn't exist
    assert abs(s["opp_attacker"] - 5 / 1216) < 1e-9
    assert abs(s["opp_random"] - 5 / 1216) < 1e-9
    assert s["opp_scenario"] is None                 # no scenario line -> unknown, not 0
    assert abs(sum(v for v in s.values() if v is not None) - 1.0 - s["opp_trained"]) < 1e-9
    assert abs(s["opp_trained"] - (912 + 205) / 1216) < 1e-9


# July 2026: the h11 token after the paren block splits the merged heuristic
# count into v1.0 (paren count minus h11) and v1.1 (h11).
_LEAGUE_H11 = (
    "2026-07-02T21:00:00+10:00 [league it=60900] games=1200 trained=0.87 "
    "(self=820 past=245 heuristic=110 attacker=15 random=10) h11=30 | "
    "heuristic_1_1=0.09(180) heuristic=0.14(2300)")


def test_parse_league_splits_heuristic_versions():
    s = parse_league([_LEAGUE_H11])[60900]
    assert abs(s["opp_heuristic"] - 80 / 1200) < 1e-9     # merged 110 minus v1.1's 30
    assert abs(s["opp_heuristic11"] - 30 / 1200) < 1e-9
    assert s["opp_heuristic12"] is None                   # pre-v1.2 line
    shares = ("opp_self", "opp_past", "opp_heuristic", "opp_heuristic11",
              "opp_attacker", "opp_random")
    assert abs(sum(s[k] for k in shares) - 1.0) < 1e-9


# July 2026: heuristic v1.2 joins the pool — a second post-paren token (h12) on
# top of h11; the paren heuristic= count is now the merged v1.0+v1.1+v1.2 total.
_LEAGUE_H12 = (
    "2026-07-05T15:00:00+10:00 [league it=74100] games=1500 trained=0.85 "
    "(self=900 past=375 heuristic=180 attacker=25 random=20) h11=60 h12=45 | "
    "heuristic_1_2=0.05(90) heuristic_1_1=0.11(400) heuristic=0.20(2900)")


def test_parse_league_splits_three_heuristic_versions():
    s = parse_league([_LEAGUE_H12])[74100]
    assert abs(s["opp_heuristic"] - 75 / 1500) < 1e-9     # merged 180 minus 60 minus 45
    assert abs(s["opp_heuristic11"] - 60 / 1500) < 1e-9
    assert abs(s["opp_heuristic12"] - 45 / 1500) < 1e-9
    shares = ("opp_self", "opp_past", "opp_heuristic", "opp_heuristic11",
              "opp_heuristic12", "opp_attacker", "opp_random")
    assert abs(sum(s[k] for k in shares) - 1.0) < 1e-9


# Aug 2026: heuristic v1.3 joins the pool — a third post-paren token (h13); the
# paren heuristic= count is the merged v1.0+v1.1+v1.2+v1.3 total.
_LEAGUE_H13 = (
    "2026-08-06T15:00:00+10:00 [league it=520000] games=1600 trained=0.84 "
    "(self=950 past=390 heuristic=205 attacker=30 random=25) h11=55 h12=40 h13=50 | "
    "heuristic_1_3=0.03(60) heuristic_1_2=0.06(120) heuristic_1_1=0.12(420) "
    "heuristic=0.22(3100)")


def test_parse_league_splits_four_heuristic_versions():
    s = parse_league([_LEAGUE_H13])[520000]
    assert abs(s["opp_heuristic"] - 60 / 1600) < 1e-9     # merged 205 minus 55/40/50
    assert abs(s["opp_heuristic11"] - 55 / 1600) < 1e-9
    assert abs(s["opp_heuristic12"] - 40 / 1600) < 1e-9
    assert abs(s["opp_heuristic13"] - 50 / 1600) < 1e-9
    shares = ("opp_self", "opp_past", "opp_heuristic", "opp_heuristic11",
              "opp_heuristic12", "opp_heuristic13", "opp_attacker", "opp_random")
    assert abs(sum(s[k] for k in shares) - 1.0) < 1e-9
    assert parse_league([_LEAGUE_H12])[74100]["opp_heuristic13"] is None  # pre-v1.3 line


# Dec 2026: the islandless v1.3.1 and v1.3.2 and the distilled v1.4 join the pool.
_LEAGUE_H14 = (
    "2026-12-06T15:00:00+11:00 [league it=9000] games=2000 trained=0.80 "
    "(self=1200 past=400 heuristic=350 attacker=30 random=20) "
    "h11=20 h12=30 h13=40 h131=90 h132=60 h14=80 | heuristic_1_4=0.02(80)")


def test_parse_league_splits_every_heuristic_version():
    s = parse_league([_LEAGUE_H14])[9000]
    assert abs(s["opp_heuristic"] - 30 / 2000) < 1e-9     # merged 350 minus the six versions
    assert abs(s["opp_heuristic13"] - 40 / 2000) < 1e-9
    assert abs(s["opp_heuristic131"] - 90 / 2000) < 1e-9
    assert abs(s["opp_heuristic132"] - 60 / 2000) < 1e-9
    assert abs(s["opp_heuristic14"] - 80 / 2000) < 1e-9


def test_parse_evals_reads_every_heuristic_version():
    line = ("2026-12-06T15:00:00+11:00 [eval it=9000 @5.10h n=100 w=6 took=140.0s] "
            "WR frozen@8800=0.520 random=0.990 attacker=0.900 heuristic=0.610 "
            "heuristic11=0.500 heuristic12=0.400 heuristic13=0.300 heuristic131=0.120 "
            "heuristic132=0.150 heuristic14=0.100")
    (row,) = parse_evals([line])
    assert row["heuristic13"] == 0.3 and row["heuristic131"] == 0.12
    assert row["heuristic132"] == 0.15 and row["heuristic14"] == 0.1


def test_parse_scenarios_both_formats():
    assert parse_scenarios([_SCENARIO_NEW]) == {12755: 304}
    assert parse_scenarios([_SCENARIO_OLD]) == {12755: 304}


def test_parse_league_renormalizes_by_grand_total_with_scenarios():
    """When the window also ran scenario games, the live writer divides every opp_* share
    by the GRAND total (league + scenario) and emits opp_scenario — the backfill must
    match, or the same iteration gets incomparable shares from the two writers."""
    grand = 1216 + 304
    for scen_line in (_SCENARIO_NEW, _SCENARIO_OLD):
        s = parse_league([_LEAGUE], parse_scenarios([scen_line]))[12755]
        assert abs(s["opp_self"] - 912 / grand) < 1e-9
        assert abs(s["opp_past"] - 205 / grand) < 1e-9
        assert abs(s["opp_heuristic"] - 89 / grand) < 1e-9
        assert abs(s["opp_scenario"] - 304 / grand) < 1e-9
        assert abs(s["opp_trained"] - (912 + 205) / grand) < 1e-9
        assert abs(sum(v for v in s.values() if v is not None) - 1.0 - s["opp_trained"]) < 1e-9


def test_parse_status_v3_game_telemetry_and_old_lines_still_parse():
    # New tokens (clip=, gap=, the games segment) parse into the report row...
    r = parse_status([_STATUS_V3])[0][0]
    assert r["it"] == 58500
    assert r["clip_frac"] == 0.08 and r["brier_gap"] == 0.07
    assert r["games"] == 128 and r["dec_per_game"] == 38.2 and r["scen_dec_per_game"] == 14.1
    assert r["trunc_rate"] == 0.05 and r["draw_rate"] == 0.01
    assert r["mirror_p1_wr"] == 0.52 and r["forced_dec_frac"] == 0.24
    assert r["collect_frac"] == 0.91
    # ...and both older formats still parse, with the new fields absent/None.
    for old_line in (_STATUS, _OLD):
        r = parse_status([old_line])[0][0]
        assert r["clip_frac"] is None and r["brier_gap"] is None
        assert "games" not in r


def test_parse_status_v3_era_critic_line():
    # The bookkeeper/public-critic era: one regex parses both eras. A v3 line
    # yields critic_* keys and carries NO legacy guesser/priv/pub fields.
    r = parse_status([_STATUS_ERA3])[0][0]
    assert r["it"] == 1800 and r["transitions"] == 520000
    assert r["critic_acc"] == 0.61 and r["critic_brier"] == 0.23
    assert r["deckout_aux_loss"] == 0.693
    assert r["clip_frac"] == 0.07
    assert "gmae" not in r and "priv_brier" not in r and "guesser_loss" not in r
    assert r["games"] == 96 and r["collect_frac"] == 0.85
    # and the legacy fixtures carry no v3 keys
    r_old = parse_status([_STATUS])[0][0]
    assert "critic_acc" not in r_old and r_old["gmae"] == 0.18


def test_parse_status_era4_full_population_telemetry():
    r = parse_status([_STATUS_ERA4])[0][0]
    assert r["it"] == 163000 and r["critic_acc"] == 0.72
    assert r["deckout_frac"] == 0.31 and r["turns_per_game"] == 21.4
    assert r["mirror_p1_wr"] == 0.50 and r["play_wr_train"] == 0.52
    assert r["past_wr"] == 0.47 and r["past_n"] == 3181
    assert r["choose_first_frac_train"] == 1.00
    assert r["games"] == 47520 and r["collect_frac"] == 0.14
    # earlier eras carry none of the new keys but still parse in full
    r3 = parse_status([_STATUS_ERA3])[0][0]
    assert "deckout_frac" not in r3 and "play_wr_train" not in r3
    assert "past_wr" not in r3 and r3["mirror_p1_wr"] == 0.49


def test_parse_status_merges_league_mix():
    r = parse_status([_STATUS], parse_league([_LEAGUE]))[0][0]
    assert r["it"] == 12755 and r["source"] == "journald"
    # league counts win over the 2-dp status value (same number, full precision)
    assert abs(r["opp_trained"] - (912 + 205) / 1216) < 1e-9
    assert abs(r["opp_self"] - 912 / 1216) < 1e-9
    assert abs(r["opp_past"] - 205 / 1216) < 1e-9
    assert r["opp_scenario"] is None


def test_parse_status_scenario_window_matches_live_writer():
    league = parse_league([_LEAGUE], parse_scenarios([_SCENARIO_NEW]))
    r = parse_status([_STATUS], league)[0][0]
    grand = 1216 + 304
    assert abs(r["opp_self"] - 912 / grand) < 1e-9
    assert abs(r["opp_scenario"] - 304 / grand) < 1e-9
    assert abs(r["opp_trained"] - (912 + 205) / grand) < 1e-9


def test_status_without_league_keeps_trained_only():
    r = parse_status([_STATUS], {})[0][0]            # no [league] line available
    assert r["opp_trained"] == 0.92                  # still read from the status line
    assert all(r[k] is None for k in
               ("opp_self", "opp_past", "opp_heuristic", "opp_attacker", "opp_random",
                "opp_scenario"))


def test_old_status_has_no_opp_fields():
    r = parse_status([_OLD], {})[0][0]
    assert r["opp_trained"] is None
    assert r["opp_self"] is None


def test_status_with_inf_and_nan_still_parses():
    """The float class must MATCH 'inf'/-inf/nan (a miss drops the whole row); the
    values themselves become None, same as the live writer's non-finite -> null."""
    rows, _ = parse_status([_INF], {})
    assert len(rows) == 1
    r = rows[0]
    assert r["it"] == 12900
    assert r["critic_loss"] is None                  # inf
    assert r["approx_kl"] is None                    # nan
    assert r["public_loss"] is None                  # -inf
    assert r["policy_loss"] == -0.020                # finite neighbours unharmed


def test_eval_with_inf_still_parses():
    recs = parse_evals([_EVAL_INF])
    assert len(recs) == 1
    assert recs[0]["frozen"] is None
    assert recs[0]["random"] == 0.94


def test_parse_eval_with_heuristic11_and_old_lines_still_parse():
    r = parse_evals([_EVAL_H11])[0]
    assert r["it"] == 61500
    assert r["heuristic"] == 0.31 and r["heuristic11"] == 0.12
    assert r["new_best"] is True
    old = parse_evals([_EVAL_INF])[0]                # pre-v1.1 panel line
    assert old["heuristic"] == 0.07 and old["heuristic11"] is None


# July 2026: heuristic v1.2 measured on the same panel (own seed band, still not
# the best.pt anchor).
_EVAL_H12 = (
    "2026-07-05T18:00:00+10:00 [eval it=74500 @385.0h n=100 w=6 took=40.0s] "
    "WR frozen@74028=0.520 random=0.970 attacker=0.930 heuristic=0.330 "
    "heuristic11=0.150 heuristic12=0.090")


def test_parse_eval_with_heuristic12():
    r = parse_evals([_EVAL_H12])[0]
    assert r["it"] == 74500
    assert r["heuristic"] == 0.33 and r["heuristic11"] == 0.15
    assert r["heuristic12"] == 0.09
    assert parse_evals([_EVAL_H11])[0]["heuristic12"] is None   # pre-v1.2 panel line


# Aug 2026: heuristic v1.3 measured on the same panel (own seed band, still not
# the best.pt anchor).
_EVAL_H13 = (
    "2026-08-06T18:00:00+10:00 [eval it=520500 @640.0h n=100 w=6 took=45.0s] "
    "WR frozen@520028=0.510 random=0.960 attacker=0.910 heuristic=0.350 "
    "heuristic11=0.170 heuristic12=0.110 heuristic13=0.060")


def test_parse_eval_with_heuristic13():
    r = parse_evals([_EVAL_H13])[0]
    assert r["it"] == 520500
    assert r["heuristic12"] == 0.11 and r["heuristic13"] == 0.06
    assert parse_evals([_EVAL_H12])[0]["heuristic13"] is None   # pre-v1.3 panel line
