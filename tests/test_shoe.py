import pytest

from cardReader.blackjack import shoe_count
from cardReader.cards import Card
from cardReader.shoeLog import ShoeLog, ShoeRound
from cardReader.table import OTHER, Hand


def card(label, order):
    return Card(order, label, 0.0, 0.0, placed_frame=1)


def hand(seat, *labels, part=None):
    return Hand(seat, [card(label, i + 1) for i, label in enumerate(labels)], part)


def test_an_empty_shoe_is_on_round_one_with_nothing_to_close():
    log = ShoeLog()
    assert log.round == 1 and log.hands_played == 0 and log.rounds == []
    assert log.close(shoe_count([])) is None               # no card was ever dealt this round
    assert log.rounds == [] and log.round == 1
    assert log.history() == [{"round": 0, "running": 0, "true": 0.0, "system": None}]


def test_a_closed_round_records_the_count_and_the_player_hands_of_two_or_more_cards():
    log = ShoeLog()
    log.observe([hand("dealer", "6C", "KS"), hand("P1", "5H", "KD"), hand("P2", "2S"), hand(OTHER, "3C", "4C")])
    log.observe([hand("dealer", "6C", "KS", "5D"), hand("P1", "5H", "KD"), hand("P2", "2S")])
    closed = log.close(shoe_count(["6C", "KS", "5H", "KD", "2S", "5D"]))   # running +2, 46 cards left
    assert closed == ShoeRound(1, 2, pytest.approx(2.26), 1, "hi_lo")
    assert log.rounds == [closed] and log.round == 2 and log.hands_played == 1
    assert log.history() == [{"round": 0, "running": 0, "true": 0.0, "system": "Hi-Lo"},
                             {"round": 1, "running": 2, "true": 2.26, "system": "Hi-Lo"}]


def test_each_round_keeps_the_counting_system_its_count_was_made_in():
    log = ShoeLog()
    log.observe([hand("P1", "KH")])
    log.close(shoe_count(["KH"]))                                   # Hi-Lo: the king is -1
    log.observe([hand("P1", "KH")])                                 # the page switches to Uston APC; the king stays
    log.close(shoe_count(["KH"], system="uston_apc"))               # Uston APC: the same king is -3
    assert [(closed.running, closed.system) for closed in log.rounds] == [(-1, "hi_lo"), (-3, "uston_apc")]
    assert [point["system"] for point in log.history()] == ["Hi-Lo", "Hi-Lo", "Uston APC"]


def test_a_hand_counts_once_it_held_two_cards_at_any_time_and_a_dealt_round_with_none_is_kept():
    log = ShoeLog()
    log.observe([hand("P1", "KS", "6H"), hand("P2", "2S")])
    log.observe([hand("P1", "KS"), hand("P2")])                     # cards picked up again before the close
    log.close(shoe_count(["KS", "6H", "2S"]))
    assert log.rounds[-1].hands == 1
    log.observe([hand("P1", "AS")])                                 # one card dealt, then the round ends
    log.close(shoe_count(["KS", "6H", "2S", "AS"]))
    assert log.rounds[-1] == ShoeRound(2, 0, 0.0, 0) and log.round == 3


def test_a_split_seat_counts_a_hand_per_part_that_reached_two_cards_else_one_for_its_pair():
    log = ShoeLog()
    log.observe([hand("P1", "8S", "8H"), hand("P2", "9S", "9H"), hand("P3", "7S", "7H")])
    log.observe([hand("P1", "8S", part=1), hand("P1", "8H", part=2),
                 hand("P2", "9S", part=1), hand("P2", "9H", part=2),
                 hand("P3", "7S", part=1), hand("P3", "7H", part=2)])
    log.observe([hand("P1", "8S", "3C", part=1), hand("P1", "8H", "KD", part=2),
                 hand("P2", "9S", "2D", part=1), hand("P2", "9H", part=2),
                 hand("P3", "7S", part=1), hand("P3", "7H", part=2)])
    log.close(shoe_count(["8S", "8H", "9S", "9H", "7S", "7H", "3C", "KD", "2D"]))
    # P1 two parts reached two cards, P2 one part, and P3 neither, so P3 counts once for its pair
    assert log.rounds[-1].hands == 4


def test_clear_forgets_every_round():
    log = ShoeLog()
    log.observe([hand("P1", "KS", "6H")])
    log.close(shoe_count(["KS", "6H"]))
    log.observe([hand("P1", "2S")])
    log.clear()
    assert log.rounds == [] and log.round == 1 and log.hands_played == 0
    assert log.close(shoe_count([])) is None                       # the open round's cards were forgotten too
