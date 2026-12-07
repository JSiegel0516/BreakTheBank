import pytest

from cardReader.blackjack import shoe_count
from cardReader.cards import Card
from cardReader.shoeLog import HandRecord, SeatResults, ShoeLog, ShoeRound, TipFigures, sum_tips, units_text
from cardReader.table import OTHER, Hand


def card(label, order):
    return Card(order, label, 0.0, 0.0, placed_frame=1)


def hand(seat, *labels, part=None, first=1):
    """A hand of the labels, numbered from `first`."""
    return Hand(seat, [card(label, first + i) for i, label in enumerate(labels)], part)


def numbered(seat, *cards, part=None):
    """A hand of (label, placement number) cards."""
    return Hand(seat, [card(label, order) for label, order in cards], part)


def results_of(log):
    return [(record.seat, record.part, record.result) for record in log.rounds[-1].records]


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
    assert closed == ShoeRound(1, 2, pytest.approx(2.26), 1, "hi_lo", [HandRecord("P1", None, "lose")])  # 15 v 21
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
    assert log.seat_results("P1") is None


def test_a_closed_round_records_each_player_hands_latest_settled_result():
    log = ShoeLog()
    table = [hand("dealer", "6C", "KS"), hand("P1", "AS", "KD", first=3), hand("P2", "9S", "8H", first=5),
             hand("P3", "7S", "7H", "KC", first=7), hand("P4", "7D", "4H", "KH", first=10), hand("P5", "2C", first=13),
             hand(OTHER, "3C", "4C", first=14)]
    log.observe(table)              # the dealer shows 16: P1's blackjack and P3's bust settle, P2 (17) and P4 (21) wait
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", None, "blackjack"), ("P2", None, None), ("P3", None, "bust"), ("P4", None, None)]
    assert log.rounds[-1].hands == 4                                 # a hand of two cards, settled or not

    table[0] = hand("dealer", "6C", "KS", "4D")                      # the dealer draws to 20
    log.observe(table)
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", None, "blackjack"), ("P2", None, "lose"), ("P3", None, "bust"),
                               ("P4", None, "win")]


def test_a_correction_before_the_round_closes_resettles_the_hand():
    log = ShoeLog()
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "KS", "8H", first=3)])         # 18 v 19: lose
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "KS", "8H", "2C", first=3)])   # a 2C misread onto P1: 20, win
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "KS", "8H", first=3)])         # Undo takes it back: lose again
    log.observe([hand("dealer", "KC"), hand("P1", "KS", "8H", first=3)])               # Undo takes the 9D: unsettled
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", None, "lose")]                 # the latest settled result stands


def test_a_hand_freezes_when_one_of_its_cards_is_removed_and_later_frames_never_change_it():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "9D")
    log.observe([dealer, hand("P1", "KS", "8H", first=3), hand("P2", "KD", "QH", first=6)])   # 18 v 19 lose, 20 win
    log.freeze(3)                                                    # the dealer collects P1's KS
    log.freeze(99)                                                   # a card never observed: nothing happens
    log.observe([dealer, hand("P1", "8H", "KH", first=4), hand("P2", "KD", "6H", first=6)])   # P1 would win, P2 loses
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", None, "lose"), ("P2", None, "lose")]


def test_a_removed_dealer_card_freezes_every_player_hand_so_a_sweep_one_card_at_a_time_keeps_the_results():
    log = ShoeLog()
    players = [hand("P1", "KS", "8H", first=3), hand("P2", "9D", "6H", first=5)]
    log.observe([hand("dealer", "KC", "7D"), *players])              # 18 v 17 win, 15 v 17 lose
    log.freeze(1)                                                    # the dealer picks up the KC first
    log.observe([numbered("dealer", ("7D", 2)), *players])          # the dealer looks unfinished: nothing settles
    log.freeze(2)
    log.observe([hand("dealer"), *players])
    log.freeze(3)
    log.freeze(4)
    log.observe([hand("dealer"), hand("P1"), players[1]])
    log.observe([hand("dealer"), hand("P1"), hand("P2", "9D", "6H", "5C", first=5)])   # a card put down late: 20
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", None, "win"), ("P2", None, "lose")]


def test_once_a_seat_is_split_only_its_parts_record_and_a_collapsed_row_records_nothing():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "9D")                              # 19
    log.observe([dealer, hand("P1", "8S", "8H", first=3)])           # 16 v 19 loses before the split
    log.observe([dealer, hand("P1", "8S", part=1, first=3), hand("P1", "8H", part=2, first=4)])
    log.observe([dealer, numbered("P1", ("8S", 3), ("KD", 5), part=1), numbered("P1", ("8H", 4), ("3C", 6), part=2)])
    log.observe([dealer, numbered("P1", ("8S", 3), ("KD", 5), part=1),
                 numbered("P1", ("8H", 4), ("3C", 6), ("9S", 7), part=2)])                  # 18 lose, 20 win
    log.freeze(4)                                                    # the 8H leaves: the split collapses
    log.observe([dealer, numbered("P1", ("8S", 3), ("KD", 5), ("3C", 6), ("9S", 7))])      # one row of 30: not recorded
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", 1, "lose"), ("P1", 2, "win")]
    assert log.rounds[-1].hands == 2


def test_a_split_seat_whose_parts_never_drew_records_one_unsettled_hand_for_its_pair():
    log = ShoeLog()
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "8S", "8H", first=3)])         # the pair loses, then is split
    log.show_tip("P1", None, "stand", [3, 4])                       # against the tip
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "8S", part=1, first=3), hand("P1", "8H", part=2, first=4)])
    log.close(shoe_count([]))
    assert log.rounds[-1].records == [HandRecord("P1", None, None, followed=False)] and log.rounds[-1].hands == 1


def test_join_drops_the_parts_and_the_seat_records_as_one_hand_again():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "9D")
    log.observe([dealer, numbered("P1", ("8S", 3), ("KD", 5), part=1), numbered("P1", ("8H", 4), ("3C", 6), part=2)])
    assert log.double_hand("P1", 1) is True
    log.join("P1")
    assert log.doubled("P1", 1) is False
    log.observe([dealer, numbered("P1", ("8S", 3), ("KD", 5), ("8H", 4), ("3C", 6))])     # 29 as one hand: bust
    log.close(shoe_count([]))
    assert results_of(log) == [("P1", None, "bust")]


def test_rescan_drops_the_open_rounds_results_and_double_flags_but_keeps_its_hands_and_the_round_open():
    log = ShoeLog()
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "KS", "8H", first=3), hand("P2", "KD", "QH", first=5)])
    log.freeze(3)                                                    # P1 is collected: 18 v 19 loses, frozen
    log.double_hand("P1", None)
    log.rescan()
    assert log.doubled("P1", None) is False
    log.observe([hand("dealer", "KC", "7D"), hand("P2", "KD", "9H", first=3)])   # read again: P2 19 v 17 wins
    closed = log.close(shoe_count([]))
    assert closed.hands == 2 and log.round == 2
    assert closed.records == [HandRecord("P1", None, None), HandRecord("P2", None, "win")]   # P1's result went


def test_double_hand_toggles_a_hands_flag_which_the_round_close_clears():
    log = ShoeLog()
    log.observe([hand("dealer", "KC", "9D"), hand("P1", "KS", "8H", first=3)])
    assert log.doubled("P1", None) is False
    assert log.double_hand("P1", None) is True and log.doubled("P1", None) is True
    assert log.double_hand("P1", None) is False and log.doubled("P1", None) is False
    log.double_hand("P1", None)
    log.double_hand("P2", None)                                      # a seat holding no cards: never live
    assert log.doubled("P2", None) is False
    closed = log.close(shoe_count([]))
    assert closed.records == [HandRecord("P1", None, "lose", doubled=True)]
    assert log.doubled("P1", None) is False and log.doubled("P2", None) is False


def test_the_double_mark_goes_off_with_its_cards_so_the_seats_next_hand_starts_unmarked():
    log = ShoeLog()
    log.observe([hand("dealer", "6C", first=1), hand("P1", "5S", "6H", first=2)])
    log.double_hand("P1", None)
    log.observe([hand("dealer", "6C", first=1), hand("P1", "5S", "6H", "KD", first=2)])   # doubled on 11: 21
    dealer = numbered("dealer", ("6C", 1), ("KC", 7), ("4D", 8))      # 20: the 21 wins
    log.observe([dealer, hand("P1", "5S", "6H", "KD", first=2)])
    assert log.doubled("P1", None) is True
    for order in (2, 3, 4):                                          # collected; the round end is never seen
        log.freeze(order)
    assert log.doubled("P1", None) is False                          # its cards left the table
    log.observe([dealer, numbered("P1", ("9C", 5), ("7D", 6))])
    assert log.doubled("P1", None) is False                          # the next hand is not lit
    log.close(shoe_count([]))
    assert log.rounds[-1].records == [HandRecord("P1", None, "win", doubled=True)]   # the doubled hand still pays 2


def test_a_hit_on_the_seats_next_hand_is_a_hit_and_a_new_mark_lands_on_its_cards():
    log = ShoeLog()
    log.observe([hand("dealer", "6C", first=1), hand("P1", "5S", "6H", first=2)])
    log.double_hand("P1", None)
    log.freeze(2)
    log.freeze(3)                                                    # the marked hand is collected
    other = ShoeLog()                                                # the same next hand with no mark ever set
    for each in (log, other):
        each.observe([hand("dealer", "6C", first=1), numbered("P1", ("9C", 4), ("2D", 5))])
        each.show_tip("P1", None, "hit", [4, 5])
        each.observe([hand("dealer", "6C", first=1), numbered("P1", ("9C", 4), ("2D", 5), ("3H", 6))])
    assert log.doubled("P1", None) is False and other.doubled("P1", None) is False
    assert log.double_hand("P1", None) is True and log.doubled("P1", None) is True   # set afresh on 9C 2D 3H


@pytest.mark.parametrize(("result", "doubled", "units"), [
    ("win", False, 1), ("blackjack", False, 1.5), ("push", False, 0), ("lose", False, -1), ("bust", False, -1),
    ("win", True, 2), ("blackjack", True, 3), ("push", True, 0), ("lose", True, -2), ("bust", True, -2),
    (None, False, 0), (None, True, 0)])
def test_a_hands_units_are_a_flat_bet_doubled_when_marked_and_nothing_when_unsettled(result, doubled, units):
    assert HandRecord("P1", None, result, doubled).units == units


def test_seat_results_sum_a_seats_records_counting_blackjacks_as_wins_and_busts_as_losses():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "9D")                              # 19
    log.observe([dealer, hand("P1", "AS", "KD", first=3), hand("P2", "KS", "8H", first=5),
                 hand("P3", "9C", "KH", first=7)])
    log.double_hand("P2", None)                                      # blackjack; a doubled loss; a push
    log.close(shoe_count([]))
    log.observe([dealer, numbered("P1", ("8S", 3), ("KD", 5), part=1),
                 numbered("P1", ("8H", 4), ("3C", 6), ("9S", 7), part=2), hand("P2", "KS", "7H", "9D", first=8)])
    log.double_hand("P1", 2)                                         # 18 loses, a doubled 20 wins; P2 busts
    log.close(shoe_count([]))
    log.observe([hand("dealer", "KC"), hand("P1", "KS", "8H", first=2)])   # the dealer never finishes: unsettled
    log.close(shoe_count([]))
    assert log.seat_results("P1") == SeatResults(wins=2, blackjacks=1, losses=1, unsettled=1, units=2.5)
    assert log.seat_results("P2") == SeatResults(losses=2, busts=1, units=-3)
    assert log.seat_results("P3") == SeatResults(pushes=1)
    assert log.seat_results("P4") is None


def followed_of(log):
    return [(record.seat, record.part, record.result, record.followed) for record in log.rounds[-1].records]


def test_a_card_arriving_scores_a_hit_against_the_tip_shown_for_the_cards_before_it():
    log = ShoeLog()
    dealer = hand("dealer", "KC")
    log.observe([dealer, hand("P1", "KS", "6H", first=2)])          # 16 against a ten
    log.show_tip("P1", None, "hit", [2, 3])
    log.observe([dealer, hand("P1", "KS", "6H", "2C", first=2)])    # the player hits: 18
    log.show_tip("P1", None, "stand", [2, 3, 4])
    log.observe([hand("dealer", "KC", "7D"), hand("P1", "KS", "6H", "2C", first=2)])   # and stands: 18 v 17
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", None, "win", True)]


def test_standing_against_a_hit_tip_is_an_ignored_hand_and_a_decision_with_no_tip_shown_is_not_scored():
    log = ShoeLog()
    players = [hand("P1", "KS", "6H", first=2), hand("P2", "9S", "8H", first=4)]
    log.observe([hand("dealer", "KC"), *players])
    log.show_tip("P1", None, "hit", [2, 3])                          # P2's tip was never shown
    log.show_tip("P1", None, "stand", [2, 9])                        # a tip for other cards: not this hand's
    log.observe([hand("dealer", "KC", "7D"), *players])              # both stand: 16 loses, 17 pushes
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", None, "lose", False), ("P2", None, "push", None)]


def test_a_card_arriving_on_a_doubled_two_card_hand_is_a_double_and_the_mark_rescores_a_three_card_hand():
    log = ShoeLog()
    dealer = hand("dealer", "6C")
    pairs = [hand("P1", "5S", "6H", first=2), hand("P2", "5D", "6D", first=4), hand("P3", "5C", "6S", first=6)]
    log.observe([dealer, *pairs])                                    # 11 against a 6
    for seat, orders in [("P1", [2, 3]), ("P2", [4, 5]), ("P3", [6, 7])]:
        log.show_tip(seat, None, "double", orders)
    log.double_hand("P1", None)                                      # marked before the card lands
    drawn = [hand("P1", "5S", "6H", "KD", first=2), hand("P2", "5D", "6D", "KH", first=4),
             hand("P3", "5C", "6S", "KS", first=6)]
    log.observe([dealer, *drawn])
    log.double_hand("P2", None)                                      # marked after it landed: the hit becomes a double
    log.double_hand("P3", None)
    log.double_hand("P3", None)                                      # and unmarked again: a hit after all
    log.observe([hand("dealer", "6C", "KC", "4D"), *drawn])          # 20: every 21 wins, and decides nothing more
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", None, "win", True), ("P2", None, "win", True), ("P3", None, "win", False)]
    assert [record.units for record in log.rounds[-1].records] == [2, 2, 1]


def test_splitting_scores_a_split_decision_which_each_part_inherits_before_its_own():
    log = ShoeLog()
    dealer = hand("dealer", "6C")
    log.observe([dealer, hand("P1", "8S", "8H", first=2)])
    log.show_tip("P1", None, "split", [2, 3])
    log.observe([dealer, hand("P1", "8S", part=1, first=2), hand("P1", "8H", part=2, first=3)])
    first = numbered("P1", ("8S", 2), ("KD", 4), part=1)             # 18
    log.observe([dealer, first, numbered("P1", ("8H", 3), ("3C", 5), part=2)])          # 11
    log.show_tip("P1", 1, "stand", [2, 4])
    log.show_tip("P1", 2, "double", [3, 5])
    second = numbered("P1", ("8H", 3), ("3C", 5), ("9S", 6), part=2)
    log.observe([dealer, first, second])                             # part 2 hits without the mark: 20
    log.show_tip("P1", 2, "stand", [3, 5, 6])
    log.observe([hand("dealer", "6C", "KC", "AD"), first, second])   # 17: both win
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", 1, "win", True), ("P1", 2, "win", False)]


def test_a_hand_frozen_with_the_same_cards_scores_a_stand_once_and_a_finished_hand_decides_nothing_more():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "7D")
    players = [hand("P1", "KS", "8H", first=3), hand("P2", "7S", "4H", "KD", first=5), hand("P3", "9C", "8D", first=8)]
    log.observe([dealer, *players])                                  # 18 wins, 21 wins, 17 pushes
    log.show_tip("P1", None, "stand", [3, 4])
    log.show_tip("P2", None, "stand", [5, 6, 7])                     # a 21 makes no decision, whatever the tip
    log.show_tip("P3", None, "hit", [8, 9])
    log.freeze(3)                                                    # P1 is collected: its stand is scored now
    log.freeze(1)                                                    # then the dealer's cards: P3 stood against the tip
    log.show_tip("P1", None, "hit", [3, 4])                          # a tip shown after the freeze changes nothing
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", None, "win", True), ("P2", None, "win", None), ("P3", None, "push", False)]


def test_tip_figures_count_scored_hands_and_split_the_units_by_followed_and_ignored():
    records = [HandRecord("P1", None, "win", followed=True), HandRecord("P2", None, "lose", followed=False),
               HandRecord("P3", None, "blackjack"), HandRecord("P1", None, None, followed=True),
               HandRecord("P2", None, "lose", doubled=True, followed=False)]
    assert sum_tips(records) == TipFigures(hands=4, followed=2, followed_units=1.0, ignored_units=-3.0)
    assert sum_tips([]) == TipFigures()
    log = ShoeLog()
    log.rounds = [ShoeRound(1, 0, 0.0, 3, records=records[:3]), ShoeRound(2, 0, 0.0, 2, records=records[3:])]
    assert log.tip_figures() == TipFigures(4, 2, 1.0, -3.0)


def test_a_split_marked_on_a_misread_pair_gives_way_to_the_unsplit_hand_a_rescan_reads():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "7C")                              # 17
    log.observe([dealer, numbered("P1", ("8S", 3), ("8D", 4))])      # the 7D misread as an 8D
    log.observe([dealer, numbered("P1", ("8S", 3), part=1), numbered("P1", ("8D", 4), part=2)])   # split by mistake
    log.observe([dealer, numbered("P1", ("8S", 3), ("4C", 5), part=1), numbered("P1", ("8D", 4), part=2)])
    log.rescan()                                                     # the misread is corrected
    unsplit = numbered("P1", ("8S", 3), ("7D", 4))                   # 15
    log.observe([dealer, unsplit])
    log.show_tip("P1", None, "hit", [3, 4])
    standing = numbered("P1", ("8S", 3), ("7D", 4), ("4C", 5))       # hits to 19 ...
    log.observe([dealer, standing])
    log.show_tip("P1", None, "stand", [3, 4, 5])                     # ... and stands, as tipped, to win
    log.close(shoe_count([]))
    assert log.rounds[-1].records == [HandRecord("P1", None, "win", followed=True)] and log.rounds[-1].hands == 1
    assert log.seat_results("P1") == SeatResults(wins=1, units=1.0)
    assert log.tip_figures() == TipFigures(hands=1, followed=1, followed_units=1.0)


def test_after_a_rescan_both_parts_of_a_fresh_split_inherit_it_even_a_part_kept_for_the_hand_count():
    log = ShoeLog()
    dealer = hand("dealer", "6C")
    log.observe([dealer, hand("P1", "10S", "10H", first=2)])
    log.observe([dealer, hand("P1", "10S", part=1, first=2), hand("P1", "10H", part=2, first=3)])
    misread = numbered("P1", ("10S", 2), ("4D", 4), part=1)          # a card read in error
    log.observe([dealer, misread, numbered("P1", ("10H", 3), part=2)])
    log.rescan()                                                    # part 1 had two cards: its entry stays counted
    log.observe([dealer, hand("P1", "KS", "QH", first=2)])           # the pair read again
    log.show_tip("P1", None, "stand", [2, 3])                        # stand on twenty ...
    log.observe([dealer, hand("P1", "KS", part=1, first=2), hand("P1", "QH", part=2, first=3)])   # ... split anyway
    first, second = numbered("P1", ("KS", 2), ("9D", 4), part=1), numbered("P1", ("QH", 3), ("9C", 5), part=2)
    log.observe([dealer, first, second])                             # each part draws to 19
    log.show_tip("P1", 1, "stand", [2, 4])
    log.show_tip("P1", 2, "stand", [3, 5])
    log.close(shoe_count([]))                                        # both stand, as tipped
    # both parts carry the split that ignored the stand tip
    assert [(record.part, record.followed) for record in log.rounds[-1].records] == [(1, False), (2, False)]


def test_a_split_seats_collapsed_row_scores_and_settles_nothing_until_join():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "7D")                              # 17
    log.observe([dealer, hand("P1", "8S", "8H", first=3)])
    log.show_tip("P1", None, "split", [3, 4])
    log.observe([dealer, hand("P1", "8S", part=1, first=3), hand("P1", "8H", part=2, first=4)])   # split: followed
    log.observe([dealer, numbered("P1", ("8H", 4), ("3C", 5))])      # the 8S left: one row of 11
    log.show_tip("P1", None, "double", [4, 5])                       # a tip for that row changes nothing
    log.observe([dealer, numbered("P1", ("8H", 4), ("3C", 5), ("KD", 6))])   # a hit to 21 against 17: no win, no hit
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", None, None, True)]

    log.observe([dealer, hand("P1", "8S", "8H", first=3)])
    log.observe([dealer, hand("P1", "8S", part=1, first=3), hand("P1", "8H", part=2, first=4)])
    log.join("P1")                                                   # one hand again: it plays and settles
    log.observe([dealer, numbered("P1", ("8S", 3), ("8H", 4), ("3C", 5))])   # 19 against 17
    log.close(shoe_count([]))
    assert followed_of(log) == [("P1", None, "win", None)]


def test_a_hand_whose_row_goes_or_drops_to_one_card_loses_its_tip_but_keeps_its_result_and_decisions():
    log = ShoeLog()
    dealer = hand("dealer", "KC", "7D")                              # 17
    log.observe([dealer, hand("P1", "KS", "2C", first=3), hand("P2", "9D", "9H", first=7)])
    log.show_tip("P1", None, "hit", [3, 4])
    log.show_tip("P2", None, "stand", [7, 8])
    log.observe([dealer, hand("P1", "KS", "2C", "4C", first=3), hand("P2", "9D", "9H", first=7)])   # P1 hits: 16
    log.show_tip("P1", None, "hit", [3, 4, 5])
    log.observe([dealer, hand("P1"), hand("P2", "9D", first=7)])     # P1's row empties; Undo leaves P2 one card
    log.close(shoe_count([]))
    # P1 keeps its loss and its followed hit, P2 its win; neither scores a stand against the tip it lost
    assert followed_of(log) == [("P1", None, "lose", True), ("P2", None, "win", None)]


@pytest.mark.parametrize(("units", "text"), [(0, "0 units"), (1, "+1 unit"), (-1, "\u22121 unit"), (1.5, "+1.5 units"),
                                             (-2.5, "\u22122.5 units"), (3.0, "+3 units")])
def test_units_are_written_with_a_sign_a_true_minus_and_the_word(units, text):
    assert units_text(units) == text
