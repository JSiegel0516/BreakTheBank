import re
from collections import Counter

import cv2
import numpy as np
import pytest

from cardReader.cards import Card, Detection
from cardReader.hud import (
    AMBER,
    BADGE,
    DUPLICATE,
    GREEN,
    GREY,
    KEY_LIST,
    KEYS,
    RED,
    DealtCards,
    Hud,
    count_cue,
    seat_title,
    status_text,
)
from cardReader.seats import SeatLayout, ZoneEditor


@pytest.mark.parametrize(("W", "H"), [(640, 360), (1280, 720), (3840, 2160)])
def test_draw_returns_the_video_with_tags_zones_edit_handles_and_the_bottom_bar(W, H):
    layout = SeatLayout(4, W, H)
    p1, dealer = layout.seats[1].polygon.mean(axis=0), layout.seats[0].polygon.mean(axis=0)
    cards = [Card(1, "KH", float(p1[0]), float(p1[1]), 1), Card(2, "BACK", float(dealer[0]), float(dealer[1]), 2),
             Card(3, "AS", float(p1[0]) + 30, float(p1[1]), 3, hidden=True), Card(4, "2C", 3, 3, 4)]  # 2C loose
    dets = [Detection("KH", 0.9, float(p1[0]), float(p1[1]), (p1[0] - 10, p1[1] - 15, p1[0] + 10, p1[1] + 15)),
            Detection("9D", 0.5, W // 3, H // 2, (W // 3 - 10, H // 2 - 15, W // 3 + 10, H // 2 + 15))]
    editor = ZoneEditor(layout)
    hud = Hud()
    hud.flash("hello")
    frame = np.zeros((H, W, 3), np.uint8)
    plain = hud.draw(frame, dets, cards, 29.7, layout)
    editor.active, editor.selected = True, 1
    editing = hud.draw(frame, dets, cards, 29.7, layout, editor=editor)
    assert plain.shape == editing.shape == (H, W, 3)                 # the frame's size: no sidebar
    assert (plain != editing).any()                                  # handles and the tint while editing
    assert (plain[-10:] != frame[-10:]).any()                        # the bottom bar is drawn
    assert frame.sum() == 0                                          # the input frame is not drawn on


def test_pop_flash_returns_the_latest_message_once():
    hud = Hud()
    assert hud.pop_flash() is None
    hud.flash("new round")
    hud.flash("camera reconnected", 2.5)
    assert hud.pop_flash() == ("camera reconnected", 2.5)
    assert hud.pop_flash() is None
    assert hud._message == "camera reconnected"              # still shown on the video until it times out


def test_boxes_take_the_colour_of_their_bound_card_and_g_hides_the_unmatched():
    W, H = 1280, 720
    layout = SeatLayout(3, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    six = Card(1, "6H", 120, 130, 1)
    misread = [Detection("9H", 0.9, 120, 130, (100, 100, 140, 160))]  # the 6H's corner, read as 9H this frame
    edge = (130, 100)                                                   # a pixel on the box's left edge
    hud = Hud()
    empty = hud.draw(frame, [], [six], 30.0, layout)
    assert tuple(hud.draw(frame, misread, [six], 30.0, layout, bound=[six])[edge]) == RED
    assert tuple(hud.draw(frame, misread, [six], 30.0, layout, bound=[None])[edge]) == GREY
    assert tuple(hud.draw(frame, misread, [six], 30.0, layout)[edge]) == GREY
    hud.show_unmatched = False
    hidden = hud.draw(frame, misread, [six], 30.0, layout, bound=[None])
    assert (hidden[edge] == empty[edge]).all()
    assert tuple(hud.draw(frame, misread, [six], 30.0, layout, bound=[six])[edge]) == RED
    assert ("G", "grey boxes") in KEY_LIST


def test_an_unmatched_box_too_weak_to_start_a_track_is_not_drawn_but_a_bound_one_is():
    W, H = 1280, 720
    layout = SeatLayout(3, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    six = Card(1, "6H", 120, 130, 1)
    weak = [Detection("6H", 0.5, 120, 130, (100, 100, 140, 160))]
    edge = (130, 100)
    hud = Hud(start_confidence=0.6)
    empty = hud.draw(frame, [], [six], 30.0, layout)
    assert (hud.draw(frame, weak, [six], 30.0, layout, bound=[None])[edge] == empty[edge]).all()
    assert tuple(hud.draw(frame, weak, [six], 30.0, layout, bound=[six])[edge]) == RED
    assert tuple(Hud().draw(frame, weak, [six], 30.0, layout, bound=[None])[edge]) == GREY


def test_bottom_bar_fits_at_720p_in_capture_mode():
    W, H = 1280, 720
    hud = Hud()
    stage_ms = {"detect": 123.4, "preprocess": 12.3}
    canvas = hud.draw(np.zeros((H, W, 3), np.uint8), [], [], 30.0, SeatLayout(3, W, H),
                      capture_mode=True, stage_ms=stage_ms, preprocess="clahe", showing_raw=True)
    keys_w = hud._size(KEYS, 0.5)[0]
    status_w = hud._size(status_text(30.0, stage_ms, True, "clahe", True), 0.5)[0]
    assert keys_w + status_w + 3 * hud.pad <= canvas.shape[1]


def test_status_shows_fps_timings_the_preprocess_mode_and_a_raw_display():
    assert status_text(29.7, {"detect": 23.41, "preprocess": 0.0}, False) == \
        "29.7 fps  detect 23.4 ms  prep off 0.0 ms"
    assert status_text(29.7, None, False) == "29.7 fps  detect 0.0 ms  prep off 0.0 ms"
    assert status_text(29.7, {"preprocess": 3.96}, False, "clahe") == "29.7 fps  detect 0.0 ms  prep clahe 4.0 ms"
    assert status_text(29.7, None, False, "gamma", showing_raw=True).endswith("prep gamma 0.0 ms  showing raw")
    assert status_text(0.0, None, True).startswith("CAPTURE MODE (no model)")
    assert status_text(29.7, None, False, camera="cam 1") == "cam 1  29.7 fps  detect 0.0 ms  prep off 0.0 ms"


def test_the_mode_and_raw_display_change_the_bottom_bar():
    W, H = 1280, 720
    layout = SeatLayout(3, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    plain = Hud().draw(frame, [], [], 30.0, layout)
    raw = Hud().draw(frame, [], [], 30.0, layout, preprocess="gamma", showing_raw=True)
    assert (plain[-40:] != raw[-40:]).any()
    assert ("P", "preprocess mode") in KEY_LIST and ("Shift+V", "raw or enhanced") in KEY_LIST


@pytest.mark.parametrize(("W", "H"), [(640, 360), (1280, 720), (1920, 1080)])
def test_no_signal_message_is_drawn_over_the_video_and_c_is_listed(W, H):
    layout = SeatLayout(3, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    live = Hud().draw(frame, [], [], 30.0, layout)
    lost = Hud().draw(frame, [], [], 30.0, layout, no_signal=True)
    centre = (slice(H // 3, 2 * H // 3), slice(W // 4, 3 * W // 4))
    assert (live[centre] != lost[centre]).any()
    assert frame.sum() == 0
    assert ("C Shift+C", "camera: retry, next") in KEY_LIST


@pytest.mark.parametrize(("true", "system", "cue", "colour"), [
    (1.5, "hi_lo", "high cards left \u00b7 favours player", GREEN),
    (1.0, "hi_lo", "high cards left \u00b7 favours player", GREEN),      # the player's edge starts here
    (0.6, "hi_lo", "high cards left \u00b7 house still ahead", AMBER),   # better for the player, house still ahead
    (0.0, "hi_lo", "even deck \u00b7 house still ahead", AMBER),
    (-0.2, "hi_lo", "low cards left \u00b7 favours dealer", RED),
    (1.5, "hi_opt_ii", "high cards left \u00b7 house still ahead", AMBER),  # its points are bigger: edge at +2
    (2.0, "hi_opt_ii", "high cards left \u00b7 favours player", GREEN),
    (1.2, "uston_apc", "high cards left \u00b7 house still ahead", AMBER),  # per half-deck: edge at +1.5
    (1.5, "uston_apc", "high cards left \u00b7 favours player", GREEN),
])
def test_count_cue_says_which_cards_are_left_and_whether_the_player_has_the_edge(true, system, cue, colour):
    assert count_cue(true, system) == (cue, colour)


def test_dealt_cards_count_the_unseen_cards_of_given_ranks():
    dealt = DealtCards(locked={"AS", "KH"}, pending={"10D"})
    assert dealt.left(["A"]) == 3
    assert dealt.left(["10", "J", "Q", "K", "A"]) == 17
    assert DealtCards().left(["A"]) == 4


def test_dealt_cards_count_copies_with_more_decks():
    dealt = DealtCards(locked=Counter({"AS": 2, "KH": 1}), pending=Counter({"AH": 1}), decks=3)
    assert (dealt.seen("AS"), dealt.copies_left("AS"), dealt.state("AS")) == (2, 1, "locked")
    assert (dealt.seen("AH"), dealt.state("AH"), dealt.seen("AD")) == (1, "pending", 0)
    assert dealt.left(["A"]) == 12 - 3 and dealt.left(["K"]) == 11
    unseen = dealt.unseen()
    assert len(unseen) == 156 - 4 and unseen.count("AS") == 1 and unseen.count("2S") == 3
    assert DealtCards(locked=Counter({"AS": 2}), decks=1).copies_left("AS") == 0  # fewer decks chosen mid-shoe


def test_dealt_cards_show_a_pending_copy_over_a_locked_one():
    assert DealtCards(locked={"KH"}, pending={"KH"}, decks=2).state("KH") == "pending"


def test_draw_in_capture_mode_with_nothing_on_the_table():
    W, H = 640, 360
    canvas = Hud().draw(np.zeros((H, W, 3), np.uint8), [], [], 0.0, SeatLayout(1, W, H),
                        capture_mode=True)
    assert canvas.shape == (H, W, 3)


NAMES = ["AS", "10H", "QD", "7C", "BACK"]


@pytest.mark.parametrize(("W", "H"), [(640, 360), (1280, 720), (1920, 1080), (3840, 2160)])
def test_card_names_draw_the_rank_and_suit_shape_never_a_suit_letter(monkeypatch, W, H):
    layout = SeatLayout(3, W, H)
    p1 = layout.seats[1].polygon.mean(axis=0)
    cards = [Card(i + 1, name, float(p1[0]) + 60 * i, float(p1[1]), i + 1, hidden=name == "7C")
             for i, name in enumerate(NAMES)]
    texts = []
    put_text = cv2.putText
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a: texts.append(text) or put_text(img, text, *a))
    hud = Hud()
    hud.show_order = True                                         # placement badges too
    frame = np.zeros((H, W, 3), np.uint8)
    bare = hud.draw(frame, [], [], 30.0, layout)
    texts.clear()
    tagged = hud.draw(frame, [], cards, 30.0, layout)
    assert (bare != tagged).any()
    assert not [text for text in texts if re.fullmatch(r"(10|[2-9AJQK])[SHDC]", text)]
    assert {"A", "10", "Q", "7", "BACK"} <= set(texts)


def test_a_name_is_as_wide_as_its_rank_and_suit_shape():
    hud = Hud()
    hud.draw(np.zeros((720, 1280, 3), np.uint8), [], [], 30.0, SeatLayout(3, 1280, 720))
    assert hud._name_size("10H", 0.8)[0] > hud._size("10", 0.8)[0]
    assert hud._name_size("10H", 0.8)[0] == hud._name_size("10S", 0.8)[0]
    assert hud._name_size("BACK", 0.8) == hud._size("BACK", 0.8)
    assert hud._name(np.zeros((50, 200, 3), np.uint8), "10H", 5, 25, 0.8, RED) == hud._name_size("10H", 0.8)[0]


def test_rotation_keys_are_listed():
    assert ("< >", "turn view") in KEY_LIST


def test_rescan_key_is_listed_and_on_the_bottom_bar():
    assert ("X", "rescan round") in KEY_LIST and "[X] rescan" in KEYS


def test_undo_and_merge_keys_are_listed_beside_rescan():
    keys = [key for key, _ in KEY_LIST]
    assert keys[keys.index("X") + 1:keys.index("X") + 3] == ["U", "M"]
    assert ("U", "undo last card") in KEY_LIST and ("M", "merge cards") in KEY_LIST


def test_video_tags_show_the_placement_badge_only_when_show_order_is_on():
    W, H = 1280, 720
    layout = SeatLayout(3, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    six = Card(1, "6H", 300, 300, 1)
    hud = Hud()
    assert hud.show_order is False
    plain = hud.draw(frame, [], [six], 30.0, layout)
    hud.show_order = True
    badged = hud.draw(frame, [], [six], 30.0, layout)
    video = slice(0, H // 2)                                     # above the bottom bar
    assert not (plain[video] == BADGE).all(axis=2).any()
    assert (badged[video] == BADGE).all(axis=2).any()
    assert ("N", "placement numbers") in KEY_LIST


@pytest.mark.parametrize("show_order", [False, True])
def test_a_held_copy_has_a_magenta_question_mark_after_its_name_on_the_video(show_order):
    W, H = 1280, 720
    layout = SeatLayout(3, W, H)
    frame = np.zeros((H, W, 3), np.uint8)
    hud = Hud()
    hud.show_order = show_order
    counted = Card(2, "KH", 300, 300, 1)
    held = Card(2, "KH", 300, 300, 1, held=True)
    video = slice(0, H // 2)                                     # above the bottom bar
    for card, marked in [(counted, False), (held, True)]:
        img = hud.draw(frame, [], [card], 30.0, layout)
        assert (img[video] == DUPLICATE).all(axis=2).any() is np.bool_(marked)


def test_the_video_zone_labels_show_display_names(monkeypatch):
    W, H = 1280, 720
    texts = []
    put_text = cv2.putText
    monkeypatch.setattr(cv2, "putText", lambda img, text, *a: texts.append(text) or put_text(img, text, *a))
    hud = Hud()
    hud.draw(np.zeros((H, W, 3), np.uint8), [], [], 30.0, SeatLayout(3, W, H),
             seat_names={"P1": "Ann", "dealer": "House"})
    for title in ("Ann", "House", "P2", "P3"):
        assert texts.count(title) == 1                             # each zone's label
    assert "P1" not in texts and "DEALER" not in texts
    for W, H in ((1280, 720), (640, 360)):
        texts.clear()
        hud.draw(np.zeros((H, W, 3), np.uint8), [], [], 30.0, SeatLayout(5, W, H))
        assert texts[:6] == ["DEALER", "P1", "P2", "P3", "P4", "P5"]  # no names: the whole seat ids


def _top_edge_midpoint(polygon: np.ndarray) -> tuple[float, float]:
    ends = np.roll(polygon, -1, axis=0)
    midpoints = (polygon + ends) / 2
    return tuple(midpoints[np.argmin(midpoints[:, 1])])


def _tilted_rectangle(cx, cy, half_w, half_h, degrees) -> np.ndarray:
    angle = np.radians(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    corners = np.array([(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)])
    return (corners @ rotation.T + (cx, cy)).astype(np.int32)


@pytest.mark.parametrize(("W", "H", "layout_of", "names"), [
    (1280, 720, lambda W, H: SeatLayout(3, W, H), {"P1": "Ann", "dealer": "House"}),
    (640, 360, lambda W, H: SeatLayout(5, W, H), {f"P{i}": "W" * 16 for i in range(1, 6)}),
    (1280, 720, lambda W, H: SeatLayout(2, W, H, [SeatLayout(2, W, H).seats[0].polygon,
                                                  _tilted_rectangle(300, 500, 120, 90, 25),
                                                  _tilted_rectangle(900, 500, 120, 90, -30)]), {}),
])
def test_each_zone_label_is_centred_on_its_top_most_edge_inside_the_polygon(monkeypatch, W, H, layout_of, names):
    layout = layout_of(W, H)
    drawn = []
    put_text = cv2.putText
    monkeypatch.setattr(cv2, "putText",
                        lambda img, text, org, *a: drawn.append((text, org)) or put_text(img, text, org, *a))
    hud = Hud()
    hud.draw(np.zeros((H, W, 3), np.uint8), [], [], 30.0, layout, seat_names=names)
    labels = drawn[:len(layout.seats)]                              # the zone labels come first
    for seat, (text, (x, y)) in zip(layout.seats, labels, strict=True):
        title = seat_title(seat.name, names)
        assert text == title or (text.endswith("..") and title.startswith(text[:-2]))
        w, h, _ = hud._size(text, 0.6)
        mid_x, _ = _top_edge_midpoint(seat.polygon.astype(float))
        assert abs(x + w / 2 - mid_x) <= 1
        half_pad = hud.pad // 2
        panel = [(x - half_pad, y - h - half_pad), (x + w + half_pad, y - h - half_pad),
                 (x + w + half_pad, y + half_pad), (x - half_pad, y + half_pad)]
        contour = seat.polygon.reshape(-1, 1, 2)
        assert all(cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0 for px, py in panel)


def test_a_zone_label_moves_below_a_notch_cut_into_a_concave_zone(monkeypatch):
    W, H = 1600, 900                                                   # text scale 1, padding 10
    dealer = SeatLayout(1, W, H).seats[0].polygon
    notched = np.array([(100, 100), (300, 100), (300, 110), (190, 110), (190, 120), (300, 120),
                        (300, 300), (100, 300)], np.int32)
    drawn = []
    put_text = cv2.putText
    monkeypatch.setattr(cv2, "putText",
                        lambda img, text, org, *a: drawn.append((text, org)) or put_text(img, text, org, *a))
    hud = Hud()
    hud.draw(np.zeros((H, W, 3), np.uint8), [], [], 30.0, SeatLayout(1, W, H, [dealer, notched]),
             seat_names={"P1": "Ann"})
    text, (x, y) = drawn[1]
    assert text == "Ann"
    w, h, _ = hud._size(text, 0.6)
    half_pad = hud.pad // 2
    contour = notched.reshape(-1, 1, 2)
    panel_points = [(float(px), float(py)) for px in range(x - half_pad, x + w + half_pad + 1)
                    for py in range(y - h - half_pad, y + half_pad + 1)]
    assert all(cv2.pointPolygonTest(contour, point, False) >= 0 for point in panel_points)


def test_a_zone_label_moves_down_where_the_zone_widens_and_is_left_out_where_nothing_fits(monkeypatch):
    W, H = 1280, 720
    dealer = SeatLayout(2, W, H).seats[0].polygon
    narrow_top = np.array([(300, 400), (310, 400), (500, 600), (100, 600)], np.int32)
    tiny = np.array([(900, 400), (904, 400), (902, 404)], np.int32)
    layout = SeatLayout(2, W, H, [dealer, narrow_top, tiny])
    drawn = []
    put_text = cv2.putText
    monkeypatch.setattr(cv2, "putText",
                        lambda img, text, org, *a: drawn.append((text, org)) or put_text(img, text, org, *a))
    hud = Hud()
    hud.draw(np.zeros((H, W, 3), np.uint8), [], [], 30.0, layout,
             seat_names={"P1": "Ann", "P2": "Bo"})
    texts = [text for text, _ in drawn]
    assert texts[:2] == ["DEALER", "Ann"]
    assert "Bo" not in texts and "B.." not in texts                     # the tiny zone has no label
    _, (x, y) = drawn[1]
    w, h, _ = hud._size("Ann", 0.6)
    half_pad = hud.pad // 2
    assert abs(x + w / 2 - 305) <= 1 and y - h - half_pad > 400 + hud.pad   # moved below the narrow edge
    panel = [(x - half_pad, y - h - half_pad), (x + w + half_pad, y - h - half_pad),
             (x + w + half_pad, y + half_pad), (x - half_pad, y + half_pad)]
    contour = narrow_top.reshape(-1, 1, 2)
    assert all(cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0 for px, py in panel)


def test_split_keys_are_listed():
    assert ("Shift+1-5", "split seat") in KEY_LIST




def test_each_card_of_a_name_is_tagged_on_its_own_bound_box_not_the_topmost_of_its_name():
    low, high = Card(1, "KH", 300, 700, 1), Card(2, "KH", 1400, 200, 1)
    dets = [Detection("KH", 0.9, 300, 700, (290, 690, 310, 710)),
            Detection("KH", 0.9, 1400, 200, (1390, 190, 1410, 210)),
            Detection("KC", 0.9, 300, 650, (290, 640, 310, 660))]   # card 1's other corner, misread
    bound = [low, high, low]
    assert Hud._card_box(low, dets, bound) == (290, 640, 310, 660)   # its own topmost box, whatever it reads
    assert Hud._card_box(high, dets, bound) == (1390, 190, 1410, 210)
    assert Hud._card_box(Card(3, "KH", 50, 50, 1), dets, bound) is None  # no box bound: its last position
