"""scripts/league_swap.py: the lander that the adversaries of a round attacked."""
from scripts.league_swap import carried_over, rounds


def test_a_rejected_round_keeps_its_champion(tmp_path):
    (tmp_path / "adversaries").mkdir()
    for name in ("r00-attacker-warm-s0", "r01-attacker-warm-s0", "r02-attacker-warm-s0"):
        (tmp_path / "adversaries" / f"{name}.pt").touch()
    for promoted in ("pi_L_01", "pi_L_03"):                              # round 2 was rejected
        (tmp_path / f"{promoted}.pt").touch()
    attacked = {k: lander.name for k, (lander, _) in rounds(tmp_path).items()}
    assert attacked == {1: "pi_S.pt", 2: "pi_L_01.pt", 3: "pi_L_01.pt"}


def test_only_adversaries_that_broke_their_lander_count():
    rows = [dict(league="a", success=dict(a=0.2, b=0.4, c=0.9)),
            dict(league="b", success=dict(a=0.1, b=0.8, c=0.1))]
    assert carried_over(rows) == (1, 2, 1)
