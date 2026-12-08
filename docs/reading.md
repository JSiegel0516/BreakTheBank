# Reading cards off the table

Part of [BreakTheBank](../README.md). Training the detector is in [training.md](training.md).

## Reading

`python read.py` serves the reader's page on `WEB_PORT` (8765) and opens it in
the default browser. The page is the reader's only screen (see
[Browser dashboard](#browser-dashboard)). It shows the video with an overlay
drawn on it by `cardReader/hud.py`:

| On the video | Meaning |
|---|---|
| Seat outlines | the dealer strip at the top and the player seats on an arc below it (`cardReader/seats.py`), each labelled with the seat's display name (`P1` or `DEALER` until renamed), centred just below the middle of the zone's top-most edge |
| Name on a card | that card's name: the rank followed by the suit's shape (`BACK` for a face-down card). `N` adds its placement number in a yellow badge before the name |
| Grey name | a hidden card: covered right now, but still in its hand until it is removed (see [Rules the tracker assumes](#rules-the-tracker-assumes)), and in the count |
| Magenta `?` after a name | two or three decks: a held copy, placed beside a card of its name but not counted until both have been seen together for `COPY_HOLD_SECONDS` (see [Decks in the shoe](#decks-in-the-shoe)) |
| Coloured boxes | corner indices the tracker has matched to a confirmed card, in that card's colour: red for hearts and diamonds, white for spades and clubs, amber for face-down. A frame that misreads the corner (a 6H read as 9H) keeps the card's colour |
| Thin grey boxes | detections not matched to a confirmed card: a card not confirmed yet, or a stray box away from every card. `G` hides them |
| `camera turned to 90 degrees: CAMERA_ROTATION = 90 keeps it` | `<` or `>` turned the view a quarter turn (see [Setting up the camera](#setting-up-the-camera)) |
| Bottom bar | the main keys (`[R] round  [X] rescan  [Shift+R] shoe  [< >] turn  [E] zones  [Q] quit`), the source (`cam 1`, or `file` or `stream`), frames per second, the milliseconds per frame spent detecting, and the preprocess mode with its milliseconds (`showing raw` when `Shift+V` shows the raw camera frame) |
| `no signal: press C to reconnect` | the camera has sent no new frame for two seconds (see [Camera disconnects](#camera-disconnects)) |

Around the video the page shows the Stream bar, Cards Left, True Count, Shoe,
Hands, and the status line.

The number is the placement order within the round: 1 is the first card
confirmed (seen for `CONFIRM_SECONDS`, about half a second), 2 the next, and so on. A
card that is covered keeps its number and comes back with it. The tags on the
video leave the number out until `N` is pressed, so the table stays readable;
the hands on the page always show it. Cards confirmed on the same frame are
numbered top to bottom, then left to right. A card slid across the table keeps
its number: the reader follows its speed and looks for it where it is going. Each tag sits on its own card's
corner boxes, so two cards of one name each keep their own tag.

### Cards Left and Hands

The page's **Cards Left** grid shows the whole deck: one row per rank (2 to
10, J, Q, K, A) and a mini card per suit (spades, hearts, diamonds, clubs).
Under a landscape video it is turned across, with a column per rank. It shows
at a glance which cards have been dealt this shoe:

| Tile | Meaning |
|---|---|
| White | not seen this shoe |
| Yellow slash and border | pending: counted this round, so a corrected misread can still change it |
| Red cross on a darkened tile | locked: counted in an earlier round of this shoe |
| Magenta ring | a `duplicate` was reported for this card this shoe (a misread, or a reshuffle without `Shift+R`) |
| Dimmed from the left | two or three decks: the share of this card's copies seen so far. One of two copies dims half the tile; it is crossed off only once every copy is seen. Its hover text says so (`KH: 1 of 2 seen, locked`) |

Each row is labelled with the rank's value in the counting system and tinted
by it: emerald above 0, grey-green at 0, and brown below, deeper for bigger
values, so -3 is darker than -1. In Hi-Lo that is emerald for 2 to 6 (+1),
grey-green for 7 to 9 (0), and brown for 10 to A (-1). The column on the right
gives how many cards of that rank are left, counting every copy. `Shift+R` clears the grid. The grid shows the shoe of
`DECKS` decks (see [Decks in the shoe](#decks-in-the-shoe)).

The page's **Hands** section lists each seat's total (`17`, `Soft 18`,
`BLACKJACK`, `BUST (24)`, `9 +1 hidden`) and its cards in placement order.
Cards outside every seat are listed as OTHER. A split seat has two lines, its
name followed by `1` and `2` (see [Split hands](#seats-hands-and-the-count)). A
card hidden longer than `HIDDEN_SECONDS` (5 s) leaves its seat's hand on the
page, and its total, but stays in the count and in the Cards Left grid (see
[Rules the tracker assumes](#rules-the-tracker-assumes)).

### What the colours mean

The Cards Left grid's colours are in the table above. The page draws the
same colours paler (see [Browser dashboard](#browser-dashboard)).

| Colour | Where | Meaning |
|---|---|---|
| Red box or name | corner index, tags, Hands | a confirmed heart or diamond (the suit colour, not an error) |
| White box or name | same | a confirmed spade or club |
| Amber box or name | same | a confirmed face-down card |
| Thin grey box | corner index | a detection not matched to a confirmed card: it has not passed the [confirmation checks](#rules-the-tracker-assumes) yet, or it is away from every card (`G` hides these). A box scoring below `CONFIDENCE` that matches no track is not drawn |
| Yellow badge | Hands, and tags after `N` | the card's placement number |
| Grey badge and name | tags, Hands | a hidden card: covered right now, still in its hand until it is removed, and in the count (the tag's badge only after `N`) |
| Magenta `?` | tags | a held copy: on the table with its number, not in the count yet |
| Amber outline | zones | the dealer's zone |
| Light blue outline | zones | a player's zone |
| Yellow tint | zones, edit mode | the zone you last clicked |
| Green, amber, or red count | True Count | green: the player has the edge (`favours player`); amber: high cards are left or the deck is even, but the house is still ahead (`house still ahead`); red: low cards are left (`favours dealer`). See [What the count's words mean](#what-the-counts-words-mean) |

### Keys

The bottom bar lists the main keys. On the page, the `?` button beside the
Settings gear, or the `?` key, opens a sheet that lists them all.

| Key | Action | Page button |
|---|---|---|
| `1` to `5` | number of players; loads your saved layout for that count, or the template | `Players` buttons on the Hands panel |
| `Shift+1` to `Shift+5` | split the pair of P1 to P5 into two hands, or join a split seat back into one (see [Split hands](#seats-hands-and-the-count)). On a US keyboard these send `!` `@` `#` `$` `%` | `Split` or `Join` on the player's line under Hands |
| `E` | edit zones by dragging on the page's video; press `E` again to save them and lock | the pencil `Edit zones` button on the Stream bar |
| `G` | show or hide the thin grey boxes, the detections not matched to a confirmed card | `Grey boxes` in the View row |
| `N` | show or hide the placement numbers on the video tags (hidden at start); the hands keep theirs | `Numbers` in the View row |
| `R` | new round: forget the table, numbering restarts at 1, the count is kept | `New round` on the Hands toolbar |
| `X` | rescan: forget this round's cards and read the table again; the count keeps only earlier rounds | `Rescan` on the Hands toolbar |
| `U` | undo: take back the card placed last this round; every other card keeps its number (see Fixing one card below) | `Undo` on the Hands toolbar |
| `M` | merge one card into another, one card placed twice: type `M`, the card to fold in, `Enter`, the card it joins, `Enter` (see Fixing one card below) | `Merge` on the Hands toolbar, with two number fields |
| `Shift+R` | new shoe: after a reshuffle, the count goes back to 0 | `New shoe` on the Hands toolbar |
| `S` | save the current frame to `data/raw/frames/` for labelling | `Save frame` in the View row |
| `C` | reconnect the camera: reopen the same source after a cable or power interruption | `Retry` in Settings |
| `Shift+C` | next camera: switch to the next camera number that opens, from 0 to 5 and round again; a new round starts and the count is kept (see [Switching cameras](#switching-cameras)) | `Next` in Settings, and the camera buttons there |
| `P` | next preprocess mode: off, gamma, clahe, auto (see [Dim or washed-out tables](#dim-or-washed-out-tables)) | `Prep:` in the View row |
| `Shift+V` | show the raw camera frame, or the preprocessed frame the detector gets | `Raw` in the View row |
| `<` / `>` | turn the view a quarter turn anticlockwise / clockwise; the message names the `CAMERA_ROTATION` that keeps it (see [Setting up the camera](#setting-up-the-camera)) | the circular arrows on the Stream bar |
| `Q` | quit (or Ctrl+C in the terminal) | `Quit reader` in Settings, after a confirmation |

Type the keys on the page; it must have focus, not a text field or dropdown.
The page's buttons (see [Browser dashboard](#browser-dashboard)) do exactly
what their keys do, with the same message.
Every event is also printed in the terminal, with the seat and the count:

```
[   412] placed   #1   10H (P1) count -1
[   530] placed   #2   6C  (P2) count +0
[   901] hidden   #2   6C  (P2)
[   966] returned #2   6C  (P2)
[  1402] placed   #3   BACK (dealer) count +0
[  1870] renamed  #3   KS (was BACK) (dealer) count -1
[  2210] round_over
[  2650] placed   #1   KS (P3) count -1
[  2650] duplicate #1   KS (P3)
```

and on quitting: `counted this shoe: 10H 6C ...` with the final running and true
count, then the average milliseconds per frame for each stage of the loop:

```
average time per frame: read 0.4 ms, preprocess 0.1 ms, detect 31.2 ms, draw 6.8 ms, stream 3.0 ms
```

The tracker times every frame by when it was captured, so its settings in
seconds take the time they say whatever the frames per second (see
[Tuning the reader](#tuning-the-reader)).

`read` is taking the newest camera frame, `preprocess` the contrast help (see
[Dim or washed-out tables](#dim-or-washed-out-tables)), `detect` the model,
`draw` the overlay, and `stream` shrinking and encoding the page's video. The
bottom bar shows the same detect and preprocess times, smoothed, while it runs.

At start-up the model line names the device the detector runs on, as in
`model models/cards/weights/best.pt on mps`: `mps` (Apple GPU), `cuda` (NVIDIA
GPU), or `cpu`. With no `--device`, the reader takes the Apple GPU, else an
NVIDIA GPU, else the CPU. On an Apple M4 Pro the GPU detects a frame in about
12 ms and the CPU in about 40 ms, with the same boxes. `--device cpu` forces
the CPU.

To find what a run spends its time on, profile it on a video file:

```bash
python read.py --source clip.mp4 --no-display --profile profile.json
```

On quit it prints each stage's mean, median, p95 and worst milliseconds and
its share of the frame, with the sustained fps, CPU use and peak memory, and
writes them to `profile.json`. Detect is split into YOLO's preprocess,
inference and non-maximum suppression, and the reader's share into camera
registration, tracking and state updates. Drawing and encoding the page's
video are timed every frame, page or not. At 4K, encoding the page's video at
Full size costs about 11 ms a frame; Half costs about 3 ms.

A `removed` line means a hidden card stayed out of sight long enough to count
as picked up (see [Rules the tracker assumes](#rules-the-tracker-assumes)). It
leaves its hand; the count is not changed.

A `duplicate` line means a face card was placed (or renamed) under a name whose
every copy was already counted this shoe. One deck holds one of each card, so a
second King of Hearts is a misread or a reshuffle nobody marked with `Shift+R`.
With two decks the third one is. The count is not changed.

A `held` line, with two or three decks, follows the `placed` line of a second
copy placed beside a card of its name. It may be that card read twice, so it is
on the table but not in the count yet. A `counted` line, with the running count,
follows once both were seen together for `COPY_HOLD_SECONDS` (1.5 s), or as soon
as the first copy is removed or renamed. A copy that leaves the table first is never counted.

A `merged` line, as in `merged   #2   2C into #1 2S`, means one card was read
twice: a corner of card 1 was misread for a moment (a 2S read as 2C, a QH read
as JH), confirmed as a card of its own, and then corrected itself to card 1's
name; or a box on card 1's pips (the two large pips of a 2 can be read as an
index) that was confirmed before card 1's second corner and so looked like a
second copy. Card 2 is folded into card 1 as `M 2 Enter 1 Enter` would fold it: it
leaves the hand, its copy leaves the count, and the running count on the line
is the count after. Number 2 is not used again this round. The log holds a
`merge` row for it, the same row the `M` key writes.

To fix a misread while the round is still open, press `X` to rescan the round.
The reader forgets every card of this round and takes this round's names back
out of the count, then reads the cards on the table again, numbered from 1.
Names counted in earlier rounds stay counted. Pressing `R` instead locks the
wrong name into the count. A rescan cannot undo a round that has already ended,
whether by `R` or by clearing the table. A card left on the table from an
earlier round is placed again after a rescan. Face up, it shows as a
`duplicate`. Face down, it is not added to the face-down count again, as long
as it lies near where it was when the round began.

**Fixing one card.** Most mistakes are one card, and two keys fix one card
without a rescan. Every other card keeps its number, and the count keeps every
other card.

- `U` (undo) takes back the card placed last this round, hidden or not. Its
  copy leaves the count, so the running count goes back to what it was before
  that card. A face-down card leaves the face-down count, and a `duplicate`
  only it reported is cleared. A face-down card left on the table from an
  earlier round stays in the face-down count, and is not added again when it
  is placed again where it lay. If its box is still on the table, the reader
  confirms it again and places it under a new number. With no card this round,
  `U` says so and does nothing.
- `M` (merge) folds one card into another when one physical card was placed
  twice. Press `M`, type the number of the card to fold in, `Enter`, the number
  of the card it joins, and `Enter`; space works as `Enter`, `Backspace` deletes
  a digit, and `Esc` or any other key cancels. While typing, the digit keys do
  not change the number of players. `M 4 Enter 2 Enter` leaves card 2, now read
  from both cards' boxes. Card 4's copy leaves the count, unless card 2 has its
  name and holds no copy yet; then card 2 takes it. Number 4 is not used again
  this round. A number with no card, or one card twice, changes nothing and
  says why.

```
--- undo: #5 KH taken back ---
--- merge: #4 6C into #2 6C ---
```

The command line:

- `--source 0` picks the camera. With an iPhone as a Continuity Camera, OpenCV
  usually numbers it 0 and the built-in camera 1; try the other number if the
  wrong one opens.
- `--source round1.mp4` reads a recorded video instead.
- `--players 5` sets the starting number of seats (`PLAYERS` in `settings.py`).
- `--log round.csv` appends every event to a CSV, with its seat and the running count.
- `--preprocess auto` picks the starting preprocess mode (`PREPROCESS` in `settings.py`): `off`, `gamma`, `clahe`, or `auto`.
- `--no-display` runs headless: no page is served and nothing is drawn. Use it
  to log a video file; stop a live source with Ctrl+C.
- `--web-host 0.0.0.0` serves the page to other devices on the network too.

macOS asks for camera permission the first time OpenCV opens a camera from a
terminal or VS Code. Grant it under System Settings > Privacy & Security > Camera.

### Browser dashboard

```
python read.py                              # page at http://127.0.0.1:8765/, opened in the default browser
python read.py --web-host 0.0.0.0           # a phone or tablet on the same Wi-Fi can open it too
python read.py --source round1.mp4 --log round1.csv --no-display   # headless: no page, for logging a video
```

The reader prints `dashboard at http://127.0.0.1:8765/` and opens that address
in the default browser; any other browser can open it too. The page shows the
video and everything else the reader shows.
It reflows to fit the browser window without scrolling sideways. A window at
least 1100 pixels wide splits into two columns, and each scrolls on its own.
The left three fifths hold the video, its Stream bar, and Cards Left. The right
holds True Count, Shoe, Hands, and the status line. Where Cards Left goes
depends on the picture's shape after any turn:

- A landscape picture (0 or 180 degrees) puts Cards Left under the video,
  turned across: a column per rank, its count value on top, a tile per suit
  below it, and the copies left at the bottom.
- A portrait picture (90 or 270 degrees) puts Cards Left beside the video, as
  a column of ranks, with the Stream bar under both.

Either way Cards Left resizes to fit the window's height. Its tiles look like
playing cards, with a big suit symbol, twice the size of the rank, and they grow
and shrink with the window. The suit labels beside the rows or above the columns
are drawn at that size too. Under a landscape video the tiles stretch to fill the
whole panel, with the rank beside its suit. Beside a portrait video they stay
card-like, 3 wide by 3.5 tall, with the rank above the suit. In a very short window
the rows stop at a readable minimum, and the left column scrolls instead.

The page switches within a frame of a turn. A narrower window stacks
everything in one column: the video, the Stream bar, True Count, Shoe, Hands,
Cards Left (as a column of ranks), and the status line.

**Turning from the page.** The two circular-arrow buttons at the right of the
Stream bar turn the view a quarter turn anticlockwise or clockwise. They do
exactly what `<` and `>` do, with the same message.

**Chips.** Poker chips in casino colours lie scattered and stacked on the felt:
white 1, red 5, green 25, black 100, and purple 500. They are decoration only.
They sit behind the sections, so they show only in the gaps: the gutters,
beside a square or portrait picture, and below a short column. They never cover
text, and they stay in place when the page reloads. The chip's design comes
from react-pokerchip by yh54321, after a design by PMK. The page redraws it in
plain CSS, and its MIT licence is in `cardReader/sidebar/PokerChip-LICENSE.txt`.

**Video on the page.** The tags, zones, and bottom bar are drawn on the video
(see [Reading](#reading)). The `Stream` buttons under it choose its size: `Full`,
`Half`, or `Quarter` of the camera's width and height. The current size is
filled in yellow, followed by the size in pixels (`960 × 540`). `STREAM_SCALE`
in `settings.py` sets the size at start (`"full"`). A smaller size costs the
reader less time per frame and sends less over the network. Detection always
uses the full frame, so a smaller size never changes what is read. The reader
encodes the video only while a page shows it. A hidden browser tab stops it,
and it starts again when the tab is shown. If the reader stops and comes back,
the video starts again by itself.

Measured on the M4 Pro on a 1080p frame: about 3.0 ms per frame at `Full`,
0.7 ms at `Half`, and 0.2 ms at `Quarter`. The status line shows the
time as `Stream ... ms`.

**Keys on the page.** Type the keys on the page:
`R` starts a new round, `M 4 Enter 2 Enter` merges, and so on. Typing goes to
the reader only when no text field or dropdown has focus. Keys held with Cmd,
Ctrl, or Alt stay the browser's own, so Cmd+R still reloads the page. A key
held down counts once. `?` opens the key sheet instead of going to the reader,
and `Q` asks first, like its button. `Enter` or space on a focused button
presses only that button.

The page is set in Inter, a font under the SIL Open Font License. The reader's
own server serves it (`cardReader/sidebar/Inter-Regular.woff2`, licence in
`Inter-OFL.txt`), so the page needs no internet connection. Only the regular
weight is bundled; the browser thickens it for bold text. Until it loads, or if
it cannot, the system font shows. The suits (♠ ♥ ♦ ♣) are drawn shapes rather
than font characters, because Inter has no spade, diamond, or club, and a system
font's suits differ between Windows and Mac. Section headings (`GAME`, `TRUE COUNT`, `SHOE`,
`HANDS`, `CARDS LEFT`) and tile labels (`BLACKJACK`, `STAND`, `WIN`) are in
capitals. Every other label and message starts with a capital and continues in
lower case, such as `Running`, `New round`, and `Split`. The video's overlay
keeps its own lower-case labels. The page is drawn on dark
casino-felt greens, so its colours are paler than the overlay's: red text is
pink, green text is mint, and the grid rows are tinted emerald above 0,
grey-green at 0, and brown below, deeper for bigger values:

| On the page | Meaning |
|---|---|
| True count | the title names the counting system (`TRUE COUNT · Hi-Lo`); below it the true count in large type, and beside it the running count at about two thirds the size (`+2.2   Running +5`). Under them, in the true count's colour, what it means and whom it favours (`High cards left · favours player`, `High cards left · house still ahead`, `Even deck · house still ahead`, or `Low cards left · favours dealer`; see [What the count's words mean](#what-the-counts-words-mean)). Hovering the true count shows how it is worked out: the running count over what the true count divides by, to one decimal (`Running +5 ÷ 1.4 decks left`, or `half-decks` in Uston APC). That divisor is the cards still in the shoe, never fewer than a quarter deck, turned into decks or half-decks (see [Seats, hands, and the count](#seats-hands-and-the-count)); at the floor it reads `0.2 decks` or `0.5 half-decks`. Then the tips lines: `Tips followed on 11 of 14 hands (79%)` and, in grey, `followed: +2 units · ignored: −2 units`, the hands scored against the page's tips this shoe, how many followed every tip they were shown, and the net units on a flat bet of the hands that followed against those that ignored one (see [Tips followed](#seats-hands-and-the-count)); before any hand is scored a grey note says `Tips are scored as hands close`. |
| Shoe | between True Count and Hands: a penetration bar filled by the share of the shoe dealt, with a yellow marker at the cut card and `31% dealt` and `Cut 75%` under it. Cards dealt are the shoe (52 per deck) minus the cards still in the shoe, before the true count's quarter-deck floor, so a face-down card never revealed counts as dealt. The shoe is past the cut card once the exact share dealt reaches it; the percentages under the bar are rounded only for display. Once the shoe is past the marker the bar turns amber and reads `Past the cut card: reshuffle due`. The cut card sits at `CUT_CARD` in `settings.py`, a share of the shoe between 0 and 1 (0.75: three quarters through). Under the bar, what is left: `Left 39 of 52`, `Tens 15 of 16`, and `Aces 3 of 4` (out of 104, 32, and 8 with two decks), each a grey label and a bold value in one size. Left is the sum of the Cards Left grid's right-hand column, and face-down cards never revealed stay in it, since each could be any unseen card. Tens are 10, J, Q, and K; aces are counted on their own. All three match the Cards Left grid. Then how rich the cards left are in tens and aces against an even share of them, in whole cards (`Rich +4 tens & aces` in green, `Poor −3 tens & aces` in red, `Even` in grey), and `Round 6 · 14 hands`, the round now open in this shoe and the player hands played in the rounds already closed. A round closes when the table has been clear for `ROUND_END_SECONDS` or on `R` (New round), and only if a card was placed in it; `Rescan`, `Undo`, and `Merge` change the open round and close nothing. A hand is a player seat, or one part of a split seat, that held two or more cards at some point in the round. A split seat counts each part that reached two cards; if neither did, the seat counts as one hand for the pair it held before the split. The dealer and loose cards are not hands. Under these, a chart of the count by round: a solid yellow true count line with round markers and a dashed blue running count line with smaller square markers drawn over it (so both show when the counts are equal), from a round-0 point at 0 through each closed round, with a legend above, a zero line, `R1`, `R2`, ... under the points (every few rounds, such as `R3`, `R6`, when the labels would crowd; every point stays), and each round's counting system and values in the hover text of its column, with the true count to two decimals (`Round 4 (Hi-Lo): true +1.25, running +5`). Changing the Count setting recounts the shoe in the new system, so where the system changed between rounds both lines break at a dotted line naming the new system. It fills the section's width at about 80 pixels tall and is drawn as inline SVG, with no chart library. Before the first round closes a grey note says the chart starts after the first round. `Shift+R` (New shoe) and Start game clear all of it |
| Cards Left | under the video, turned across, or beside a portrait video (see above): one row per rank (a column when across) with its value in the counting system, a mini card per suit, and how many of that rank are left. Unseen cards are white. A card counted this round has a yellow slash and border. A card counted in an earlier round has a red cross on a darkened tile. A duplicate is ringed in magenta. With two or three decks a card with copies left is dimmed from the left by the share seen, and its hover text says so (`KH: 1 of 2 seen, locked`); the column on the right counts copies |
| Hands | one line per seat: its name (click it to rename the seat, see below) with a small grey chip of the seat's results this shoe (`4-1-3 +1.5`: wins-pushes-losses and the net units on a flat bet; see [Hand results](#seats-hands-and-the-count)), its cards in placement order (a numbered badge, then the rank and suit), its total, and for a player seat a [tip](#tips): the play the unseen cards favour, how strongly, and its lead in hundredths of a bet, or a bet tip on an empty seat. A covered card is greyed out. A player holding a pair has a `Split` button; a split seat has two lines, `<name> 1` and `<name> 2`, each with a `Join` button. A player hand of two or three cards has a `Double` toggle, lit yellow while the hand is marked doubled. Lines glow and gain tags as hands finish (see Outcome cues below). A row of tiles under a hand gives its odds from the unseen cards (see Odds row below). When Hands is narrower than about 640 pixels the cards drop under the seat and total, and a player's buttons and tip take a line of their own |
| Edit zones | while `E` is on, a yellow-bordered strip under the video lists the mouse controls for the zones (see [Adjusting the zones](#seats-hands-and-the-count)) |
| Hands toolbar | the heading reads `HANDS (2 players)`. Beside it, `Players` buttons `1` to `5` and `Decks` buttons `1` to `3` (see [Decks in the shoe](#decks-in-the-shoe)), the current ones lit yellow. The row below holds `New round`, `Rescan`, `Undo`, `Merge`, and `New shoe` |
| View row | under the Stream bar, toggles lit yellow when on: `Grey boxes` (`G`), `Numbers` (`N`, the placement numbers), `Prep: <mode>` (`P`; a click moves to the next preprocess mode), and `Raw` (`Shift+V`, the raw camera frame). `Save frame` (`S`) sits at its right |
| Settings | the gear button at the right of the `GAME` heading opens a panel: the `Model` dropdown, `Count` buttons (`Hi-Lo`, `Hi-Opt II`, `Uston APC`), `Camera` buttons `0` to `5` with `Retry` (`C`) and `Next` (`Shift+C`), and `Quit reader`. The current count and camera are lit (see below). `Esc`, the gear again, or a click outside closes it |
| Key sheet | the `?` button beside the gear, or `?` on the page, lists every key in groups: Table, Video overlay, Picture, Camera, and More. `On this page` adds `?` for this list, `W D N` in a mistake popup, and `Esc` to close a popup or panel. `Esc`, `Close`, or a click outside closes it |
| Status line | the model running, frames per second, detect and preprocess milliseconds, the preprocess mode, the video's milliseconds while it is shown (`Stream 2.3 ms`), `Showing raw`, `No signal`, and the messages the reader flashes, with a capital first letter (`New round`, `Camera turned ...`) |

The page needs no reload. It changes within a frame of the reader, and a message
shorter than a frame still appears once. The reader sends the page an update
only when something on it changed, plus one every half second so the frames
per second stay current. If the reader stops, the status line says
`Not connected`, and the page catches up by itself once the reader is back.

**Buttons.** A button does exactly what its key does, with the same message on
the page and on the video: new round, new shoe, players, reconnect, and so on.
Buttons show plain labels; hover over one to see its key, such as
`New round (R)`. Every key has a button except `Shift+1` to `Shift+5`, whose
buttons are `Split` and `Join` on the Hands lines.
The reader acts on it at its next frame. Several presses at once, or a button
and a key together, are taken one per frame in order, so each sees what the one
before did (a second turn turns the already-turned view) and each message
shows. A zone drag's mouse events waiting together are done together in one
frame, in their place among the presses, so a drag behind a key keeps up and
its release still comes before a New round pressed after it. The page sends one press at a time, in the order you click, each once
the reader has taken the one before, so a slow request is never overtaken. A
control with no key (a Settings choice, the decks, a seat rename, a Game bar
button) acts at once, unless a key is still waiting: then it waits its turn
behind that key, so page order holds. New round, a Count switch, then End game
closes the round in the old system, switches, then saves the game. When a
recording ends, the reader stops taking presses at once: everything it took by
then, even while it found the end, is still done in order before it stops, up
to a `Quit`, which stops it there and skips anything behind it (an `End game`
after `Quit` is not saved). A press sent after that is refused with `The reader
did not take that button` rather than taken and dropped. Each key gets the last
frame turned as far as the view is by then. A recording that never gave a
usable frame just stops, and nothing it took is done. `Quit reader` asks for confirmation first, since
quitting cannot be undone from the page.

**Merging from the page.** The `Merge` button opens two number fields in its
place, `Merge [#] into [#]`: the card to fold in, then the card it joins. `Enter` in the first field
moves to the second, and `Enter` with both filled merges, as typing `M` does. `Esc`, or clicking away from both fields, closes them unchanged.

**Outcome cues.** The Hands lines show how each hand stands. A player
blackjack sets off confetti over the whole page for about 3.25 seconds, once
per hand, and its line glows gold. A player 21, or a hand that beat the dealer,
gets a gold outline and a gold total; a win also gets a `Win` tag. A bust has a
red total and a red glow. A hand that lost turns grey with a `Lost` tag, and a
push gets a plain `Push` tag. The dealer's line pulses amber when the dealer
has blackjack or 21, or when any player hand lost, and turns red when the
dealer busts. Win, push, and lose wait until the dealer is finished: no card
face down and a total of 17 or more, or bust. The dealer stands on soft 17. A
blackjack pushes only against a dealer blackjack. When the operating system
asks for reduced motion, the page skips the confetti and holds the dealer's
amber outline still; the glows and tags stay. The cues are on the page only:
the video, the terminal, and the `--log` CSV are unchanged.

**Odds row.** A row of tiles under a hand gives its chances as whole
percentages. Each tile has a short bold label over a large percentage, so the
row reads from across the table; it wraps onto more lines when the page is
narrow. The percentages are exact against the unseen cards: the shoe minus every face
seen this shoe, with each copy of a card counted, so two decks hold eight aces. A face-down card never turned up is one of those unseen cards,
so it counts as a random draw from them. The dealer's tiles play the dealer
out card by card from those unseen cards, standing on 17 (soft 17 included),
so they are exact too.

| Hand | Odds row |
|---|---|
| Player with two or more cards, still playing | five tiles, `21 8%`, `20 8%`, `19 8%`, `18 6%`, and `BUST 60%`: the chance the next card brings the total to each of 21, 20, 19, and 18, or busts. A soft hand counts its ace as 1 when 11 would bust. Under it, a second row headed `STAND` with three tiles, `WIN 42%`, `PUSH 0%`, and `LOSE 58%`: the chance the hand wins, pushes, or loses if it stands now. A dealer bust or a lower dealer total wins; a dealer blackjack loses |
| Empty player seat | one tile, `BLACKJACK 5%`: the chance of a two-card blackjack, 2 × aces/N × tens/(N − 1) for N unseen cards |
| Player with one card | one tile, `BLACKJACK 31%`: the chance the second card makes a blackjack; 0% unless the card is an ace or a ten-value card |
| Dealer with one card up and one face down | `BLACKJACK 31%`, the chance the hole card makes a blackjack (0% unless the up card is an ace or a ten-value card), then the dealer's final totals `21 5%`, `20 13%`, `19 13%`, `18 13%`, `17 13%`, and `BUST 12%`. Here `21` leaves blackjack out, so every tile is a separate outcome. With an ace up, an `INSURANCE` tile follows: `TAKE` when more than a third of the unseen cards are ten-value, else `SKIP`. Insurance pays 2 to 1, so a third is the break-even point |
| Dealer still drawing with no face-down card | the six final-total tiles, `21` to `BUST`, without `BLACKJACK` or `INSURANCE` |
| Finished player hand (bust, blackjack, 21, or a win, push, or loss) | a row headed `Odds were`. Its first tile, such as `21 8%` or `BUST 31%`, is the chance the last card made the hand's result: the hand without that card drawing from the unseen cards plus that card. The tile is the hand's total for a hand that stood. A blackjack shows `BLACKJACK 5%`, the empty seat's chance of a two-card blackjack with both its cards back among the unseen cards. Once the dealer has finished, a second tile, `WIN 42%`, `PUSH 6%`, or `LOSE 52%`, is the chance of that result when the hand stood: the `STAND` figure against the dealer's up card alone, with the hole card and the dealer's later cards back among the unseen cards |
| Finished dealer | a row headed `Odds were` with one tile, such as `19 13%`, `BUST 31%`, or `BLACKJACK 5%`: the chance of the dealer's final from its up card alone, with its other cards back among the unseen cards. `21` leaves blackjack out, as above |

Each tile is rounded to a whole percent on its own, so a row may sum to 99% or
101%. The `Odds were` figures take the dealer's first card placed as its up card.
Cards dealt to other seats since stay seen, so the figures are close rather than a
replay of the shoe. There is no live odds row for loose cards (OTHER), for a finished hand
(blackjack, 21, bust, or a win, push, or loss), for a hand with a face-down
card, or for a dealer with no card face up or that has finished drawing. Loose
cards and hands still playing get no `Odds were` row, and neither does a finished
hand when nothing is unseen. The
dealer's tiles and every `STAND` row are also left out when so few cards are
unseen that the dealer could run out before finishing, since the chances would
then be incomplete. There is no `STAND` row for an empty seat or a one-card
hand. Ten-value cards are 10,
J, Q, and K. The odds are on the page only.

**Renaming players.** Click a seat's name under Hands (`P1`, `DEALER`) to type
the player's name, up to 16 characters. Enter saves it; Escape, or clicking away
without a change, cancels. The other lines' cards and tips keep updating while you
type, and the field keeps what you typed. The new name shows on the page and in the video's
zone label within a frame, with a message such as `P1 is now Ann`. Clear the
field and press Enter to go back to `P1`. A name longer than 16 characters, or a
seat not at the table, is refused with a message. Names are saved in
`data/seats.json`, so they come back when the reader restarts, and they belong to
the seat, whatever the player count. The page and the zone labels on the video
use them; the terminal and the `--log` CSV keep the seat ids (`P1`), so
`evaluate.py` scores any run. A zone label stays inside its zone: where the zone narrows towards its top edge, or
an edited zone has a notch there, the label moves down, at most to the zone's middle, and a name that still crosses the
outline is shortened to fit, ending it in `..`. A zone too small for any label shows none. The
video's labels draw letters outside plain ASCII (such as `é`) as `?`. OTHER cannot be renamed. Both lines of a split seat rename the same seat.

**Splitting a pair.** A `Split` button appears on a player's line while it holds
exactly two face-up cards of equal value (a jack and a queen are a pair of tens).
Clicking it does what `Shift+1` to `Shift+5` do, with the same
message; a split line's `Join` button undoes it. The dealer and OTHER lines never
have either button.

**Marking a double.** The camera cannot tell a double from a hit followed by a
stand, so you mark doubles. A `Double` toggle sits beside `Split` on a player
hand holding two or three cards. Click it when the player doubles: it lights
yellow, the message says `P1 doubled` (`P1 2 doubled` on a split line), and the
hand counts twice in the seat's results (see [Hand results](#seats-hands-and-the-count)).
Click again to unmark it. The mark belongs to the hand's cards, not the seat: it
goes off once those cards are collected, so the seat's next hand starts unmarked
even when the reader missed the round's end (the next hand dealt within
`ROUND_END_SECONDS` of clearing, or a card left in view). A doubled hand that was
collected still counts twice. The mark also clears when the round closes, on
`Rescan`, on `Join`, and at `End game`. There is no key for it: `D` belongs to the
mistake popup.

**Switching models.** The `Model` dropdown in Settings lists every trained run in `models/`
that has `weights/best.pt`, by folder name, with the live model first as
`Cards (live: <run>)`. The one running is selected, and the status line names it.
Choose another to try it without restarting: the status line says
`Loading <run> ...`, the video pauses while the model loads (a few seconds), then
the terminal prints `model <run> on mps` (or `cuda`, `cpu`) and the page's status
line shows `Model <run>`. The cards on the table, their numbers, and the count are kept. In
capture mode (no model at start-up) choosing a model starts detection. The model
is loaded with the same `--imgsz`, `--conf`, and `--device` as at start-up, and
the next start uses `--model` (or `MODEL_PATH`) again; promote a run with
`python train.py --promote` to make it the default. A run trained while the reader is open
appears after the next switch. A path outside `models/`, a run without weights,
or a file that fails to load is refused with a message, and the model running
stays.

**Switching counting systems.** The `Count` buttons in Settings are `Hi-Lo`,
`Hi-Opt II`, and `Uston APC` (see [Counting systems](#seats-hands-and-the-count)),
with the current one lit. The reader starts on
`COUNT_SYSTEM` in `settings.py`. Click another and the reader recounts every
card seen this shoe in it at once. The terminal prints
`--- counting with Uston APC: running count +3 ---`, and the page and the
video flash `counting with Uston APC`. The count title, the running and true
counts, the grid's value column and shading, and the `--log` running count all
follow. There is no key for it. The next start uses `COUNT_SYSTEM` again.

**Switching cameras.** The `Camera` buttons in Settings run `0` to `5`, with
the one in use lit; clicking one opens it, as `Shift+C` does for the next
camera (see [Switching cameras](#switching-cameras)). `Retry` reopens the same
camera, as `C` does, and `Next` does what `Shift+C` does. A video file shows
`File` before the buttons and greys them out; a stream shows `Stream`.

**Changing the decks.** The `Decks` buttons beside the Hands heading set 1, 2,
or 3 decks; see [Decks in the shoe](#decks-in-the-shoe).

**Without a page.** `--no-display` runs the reader headless: no page is served
and nothing is drawn. Use it to log a video file, as in
`python read.py --source round1.mp4 --log round1.csv --no-display`. Stop a live
source with Ctrl+C.

**Port.** The page is served on `WEB_PORT` in `settings.py` (8765). If another
program has it, the reader stops with
`could not serve the page on 127.0.0.1:8765 (...): set WEB_PORT in settings.py to a free port`.

**On a phone or tablet.** By default only this computer can open the page.
`--web-host 0.0.0.0` lets any device on the same network open it, with no
password, so use it only on a network you trust. Then:

1. Find this computer's address. On macOS, run `ipconfig getifaddr en0` (Wi-Fi),
   or see System Settings > Wi-Fi > Details. It looks like `192.168.1.23`.
2. On the phone, open `http://192.168.1.23:8765/` (your address, then the port).
3. If it does not load, macOS may be blocking incoming connections: allow
   Python under System Settings > Network > Firewall > Options.

The video at `Full` can need several megabytes per second, so choose `Half` or
`Quarter` on a phone; the choice applies to every page that has the video open. The phone's
buttons work like the keys on the computer, so anyone who can open the page can
also start a new shoe or quit the reader.

### Logging a game

The `GAME` bar at the top of the page's right column scores the reader on a
real game while you play it. You log only its mistakes; every other card it
counts is taken as correct.

1. Click `Start game`, choose 1 or 2 decks, and type a label if you like (the
   lighting, such as `dim lamp`). `Enter` or `Start` begins the game. It starts
   a new shoe at that deck count.
2. Play as usual. When the reader gets a card wrong, click the card. You can
   click its tag on the video, its numbered chip under Hands, or its Cards Left
   tile. A tile only opens for a card counted this game, and it picks this
   round's latest copy of that name. A popup names the card (`#4 6H (P1)`).
   Press a key, or click its button:

   | Key | Mistake |
   |---|---|
   | `W` | Wrong card: it was read under the wrong name. Type its real name, in any case (`ah`, `10d` or `td`, `Qs`, `back`), then `Enter` |
   | `D` | Double count: one physical card was counted twice. Mark the extra copy. Two-deck games only |
   | `N` | Not a card: something was counted that is no card (a chip, a glare) |
   | `Esc` | Close the popup |

   A 1-deck game offers no `D`. With one deck the reader never counts a card's
   name twice: a second copy is flagged as a duplicate and left out of the count.
   So the popup shows only `W` and `N`, with the line `1 deck: no card is counted
   twice. Use N for an extra card.`, and `D` flashes that line. One card counted
   again under another name is an extra card: mark it `N`, which scores the same
   way. The Game bar's tally and the summary show `–` for double counts.

   A card the reader never counted is a missed card. Click the empty felt where
   it lies, or the `Missed card` button, and type its name. A name that is no
   card is refused, and the field stays open.
3. The bar shows the decks, the label, the time since the start, and a tally:
   cards counted, then each kind of mistake. It also lists the last three
   marks, each with a `Clear` button. `Undo mark` removes the latest mark.
   Clicking a marked card shows its mark with `Clear mark`. Marked cards wear
   a dashed amber ring on their chip and tile for the rest of the round.
4. Click `End game` and confirm. The summary opens over the page, and it is
   saved as a PNG plus a CSV of every mark, in `GAMES_DIR` (`results/games/`,
   which git ignores). The file name is the start time and the label, for example
   `2026-12-03_214012_dim-lamp.png`. `Close` or `Esc` puts the summary away.
   This preview needs the reader still running. If the game is saved as a
   recording ends (End game pressed on its last frames), the reader stops
   without updating the page, which still shows the game running: open the PNG
   and CSV from `results/games/` instead.

The summary gives the date, the decks, the label, the model, the preprocess
mode, the length of the game, and the mean brightness of the video (0 to 255,
sampled once a second). It shows these figures:

- **Accuracy:** correct cards divided by real cards.
- **Correct cards:** counted, minus wrong, double, and not-a-card marks.
- **Real cards:** counted, minus double and not-a-card marks, plus missed cards.

It also has a chart of mistakes by kind and a table of every mark. It gives the
reader's running count beside the corrected one, worked out from the cards as
they really were. A **Count by round** panel draws the true count (solid yellow,
round markers) and running count (dashed blue, square markers) at the close of
each round, as the page's Shoe section does, labelled `R1`, `R2`, ... (every few
rounds, such as `R3`, `R6`, when the labels would crowd). Shift+R during a game
starts a new shoe and keeps the cards already counted and the rounds already
closed in the game; the panel leaves a gap with a dashed `new shoe` line where
the new shoe began and numbers its rounds from `R1` again. The panel names the
counting system the lines start in at its top left, and marks every change of
system in one of two ways. A change between two rounds of the same shoe breaks
the lines at a dotted line naming the new system. A change at a new shoe, where
the new shoe is counted in a different system from the end of the shoe before,
names the new system on that shoe's dashed line (`new shoe · Uston APC`); a new
shoe in the same system says only `new shoe`. A **Results by seat** table
gives each seat's hands, wins-pushes-losses, and net units over the whole game
(see [Hand results](#seats-hands-and-the-count)), and beside it the tips
followed, as the True Count section shows them (see [Tips followed](#seats-hands-and-the-count)).
The CSV holds one row per mark, a blank row, the figures as
`figure,value` rows, a blank row, then a rounds table with the columns
`shoe,round,running,true,hands`: the shoe's number in the game, the round's
number in that shoe, the counts as it closed, and the player hands it held. The
figures' `count_system` is the system the game started in; the table does not
name each round's system, so a switch mid-game shows only on the PNG. After
another blank row comes the results by seat, with the columns
`seat,hands,wins,blackjacks,pushes,losses,busts,unsettled,units`, then a blank
row and the tip figures as `tips,value` rows: `hands`, `followed`,
`followed_units`, and `ignored_units`.

End game also saves a **results dashboard** beside them, `<game>_results.png`,
and the page shows it under the summary. It compares each seat's wins, pushes,
and losses in this game with its totals over every game saved in
`results/games/`, this one included, read back from their CSVs. Seats are
matched by position (`Dealer`, `P1` to `P5`), whatever they were renamed to.

- **Bars:** each seat is a bar split into wins (mint), pushes (grey), and
  losses (pink), as shares of its settled hands, labelled `50% (4)`. Blackjacks
  are a darker green slice of the wins, and busts a darker red slice of the
  losses. At the bar's end: `9 hands · 5-1-3`, any unsettled hands (counted in
  hands, not in the shares), and the blackjacks and busts.
- **Dealer:** mirrors the players. Every player loss is a dealer win, with player
  busts its darker slice. Every player win is a dealer loss, with player
  blackjacks its darker slice. Pushes are shared.
- **Win share by game:** a small line per seat of its win share in each saved
  game, oldest first, between 0% and 100% with a dotted 50% guide. Games with no
  settled hand are left out, and the seat's latest share sits by its last point.
- **Older games:** a CSV saved before results were kept counts as a game played
  but adds no hands; the header says how many there are.

End game keeps page order (see [Browser dashboard](#browser-dashboard)), so a
New round pressed just before End game is closed and saved with the game, even
on a recording's last frame. End game takes the cards counted and the rounds
closed as the reader has them then, so an Undo just before it is saved too.

To compare lighting, run one game per setting with its own label, and compare
the PNGs or the CSVs. For a recorded video, scoring after the fact with
`evaluate.py` still works (see [Scoring a recorded run](#scoring-a-recorded-run)).

### Deck profiles

`cardProfiles.yaml`, beside `settings.py`, describes each deck the reader may
see, in units of the seed diagonal: the distance between the centres of a
card's two corner indices. `CARD_PROFILE` in `settings.py` names the one in
play. Two ship:

| Profile | What it holds |
|---|---|
| `standard_345` | the default 3:4:5 corner rectangle (0.6 by 0.8 of the diagonal), locked |
| `team_deck` | your deck's shape, measured from its card art (0.576 by 0.818, between the ranks' centres, as the detector boxes the rank) |

`span_per_index` is the seed diagonal in corner-box lengths, as the detector
boxes this deck. It is `null` until calibrated: the reader then measures the
span on the table in the first second instead. Calibrate it from a recording
of a few cards lying still with both corners in view:

```bash
python calibrate.py --list
python read.py --source deck.mp4 --record deck.jsonl --no-display
python calibrate.py --from-recording deck.jsonl --name team_deck
python calibrate.py --from-art data/raw/cardArt --name team_deck   # the shape, from train.py --extract-art
```

A locked profile changes only with `--unlock`. Only two-index decks (rank and
suit in two opposite corners) are supported. A deck printed in all four
corners shows four corner boxes per card, so with two or three decks each card
would be read as two.

### Camera calibration

The reader tracks cards in a reference view: the first frame of the session
with enough table texture. Each frame is matched against it from the table's
own texture (print, chips, the rail, the felt), and the boxes are mapped into
it before tracking. So a nudged or knocked camera leaves seats and cards where
they were on the table, and the overlay follows the table.

- A move bigger than 5% of the frame in one frame is taken only once three
  frames in a row agree on it, so a glitch never moves the table.
- When too little of the table can be matched (a hand over most of it, a
  covered lens), the last good position is held and the status bar shows
  `held` in amber until it recovers.
- Lock in Settings freezes it, with the rest of the calibration.
- `MOTION_COMPENSATION = False` in `settings.py` turns it off. Turning the
  view (< or >) starts a new reference view.

Plain felt with nothing printed on it may hold too little texture; the
status line in Settings says how many points the camera is followed by.

To calibrate, open Settings and press Calibrate. The video pauses, a card
template appears over it, and a toolbar opens under the video:

1. Lay one card face up in view, with both corner indices showing.
2. Drag the template over it. Turn it with the round knob above, and size it
   with the corner squares, or type x, y, angle and scale.
3. Press Snap. The template jumps onto the card's two corner boxes when they
   fit; the seed rectangle turns solid.
4. For a tilted camera, choose Perspective and drag each outline corner onto
   the card's corners. Place them as exactly as the video allows: one card is
   a short baseline, so a corner 1 px off already gives cards across the table
   a 4% distance error, more than Snap's 3.8% on a 6% tilt
   (`python replay.py --calibration`). Hybrid's refinement from the cards' size
   is often the better route.
5. Press Apply. Cancel leaves the calibration as it was.

White is the card outline and yellow the corner rectangle. A solid line was
measured on this table; a dashed one is assumed from the deck profile. Last
good puts back the template last applied, even from an earlier session, and
warns when the frame size or the cards' size no longer match.

The modes in Settings:

| Mode | What changes the calibration |
|---|---|
| Auto | The cards' measured size and tilt only |
| Hybrid | The template is the base; the cards' size refines it by up to 10%. A bigger change holds it, shown amber in the status bar. |
| Manual | Only the template |

Lock stops every change, Apply included. Reset forgets the calibration.

Calibration quality is the reprojection error, in pixels, always shown as a
number. The word beside it follows fixed thresholds: good up to 3 px, check
up to 8 px, poor above. A snap fits the two corners exactly, so its checks
are shown instead: the two boxes' size ratio, the span against the deck
profile, and how far the snap moved. The applied calibration is saved in
`data/cameras.json`, which is not committed, like `seats.json`.

**Which tool when.**

| Camera | Do this |
|---|---|
| Straight down | Nothing is required: tracking works in image pixels. Calibrate once (Snap on one card, Apply) to give the page a quality figure and table units. |
| Slightly tilted (near cards look up to about 10% bigger) | Snap on one card near the middle and choose Hybrid. The cards' measured sizes refine the scale across the table. |
| Clearly tilted | Snap, then Perspective, placing the corners as exactly as the video allows. Check the quality figure. If far cards land in the wrong seat, go back to Snap and Hybrid (see the note on step 4). |
| Moved since the last session | Last good, then check the warning. If it says the frame size or card size changed, calibrate again. |

**Lock** freezes the calibration and the camera following. Use it once the camera is fixed and the
calibration is good, so a passing hand or a knock cannot change it.

**What is saved.** Apply writes the calibration and the template to `data/cameras.json` as "last good".
After a restart, Calibrate and then Last good bring it back. The template is drawn dashed until it is snapped
again. Cancel, and Reset on the calibration toolbar, change nothing saved. Reset in Settings forgets the
calibration in use, but keeps the saved one for Last good.

**Troubleshooting.**

| What you see | Why | What to do |
|---|---|---|
| Snap says no card of one name at both anchors | The template is too far from the card, or the card shows one corner | Drag the template so its yellow anchors sit on the two corner indices, then Snap again |
| Snap says the two boxes differ in size | The anchors found corners of two different cards | Move to a card standing alone |
| Status bar `held` in amber | Hybrid refinement wanted more than a 10% change, or the camera could not be followed (a hand over the table, a covered lens) | Wait for the hand to pass. If it stays amber, the camera has moved: calibrate again |
| `camera followed by` a low number of points | Plain felt holds little texture | Add something printed to the table edge. If it is often held, report it (TD-30) |
| Cards in the wrong seat after a camera nudge | The nudge was bigger than 5% of the frame and is still being confirmed (3 frames) | Wait a moment; if it stays, press Calibrate and Snap again |

### Decks in the shoe

The reader starts with `DECKS` decks in the shoe, from `settings.py`: 1, 2, or
3. The browser page's `Decks` buttons, beside the Hands heading, set it
directly; the current number is lit yellow. The
terminal prints `--- 2 decks: running count +1, 103 cards left ---` (with
`, 2 face down` before the dashes while face-down cards are unrevealed), and both
the page and the video flash `2 decks`. There is no key for it.

Changing the number recounts the cards already seen against the new shoe.
Nothing is cleared, so press `Shift+R` as well when the decks were reshuffled.
Lowering the number keeps every copy seen, but counts at most one per deck:
two Kings of Hearts seen in a 2-deck shoe count once at 1 deck, and twice
again at 2 or 3.
Cards left counts down from 52, 104, or 156. Tens are out of 16 per deck, and
aces out of 4 per deck. The odds row draws from every copy left.

With more than one deck a card can really appear twice. Each card may be
counted once per deck; one more read of it is a `duplicate`. Two corners of
one card still join into one card when they are close: up to
`SAME_CARD_DISTANCE` apart (12% of the frame width, about 230 px at 1920 wide,
more than a card's diagonal from 50 to 80 cm up). A card of the same name
farther away is a second copy. If your camera is closer and a card's diagonal
is longer than that, every card is read as two copies: measure one corner
index to the other in a saved frame (`S`) and raise `SAME_CARD_DISTANCE` above
it. The reader also measures face-down cards as it sees them and widens the
distance on its own to 1.2 times their diagonal, so after the first hole card
even oversize cards join their own corners. A card that is covered or moved
comes back as the same card, wherever it lands. Once it has been removed
(`HIDDEN_SECONDS`), it is placed again as a new copy and counted while copies
are left.

A corner misread for a moment does not count twice. A 2S whose bottom corner
reads 2C for a second is confirmed as two cards, 2S and 2C, and the count
moves for both; when the vote on that corner corrects itself to 2S, card 2 is
folded back into card 1 and printed as `merged` (see the terminal events
above). A corner misread for good is handled once the reader has measured how
far apart a card's two corners lie, from the cards it has seen with both in
view (about a second of one card): a 2C corner about that far from a 2S
showing one corner is the 2S's other corner, joins it, and the card keeps the
name 2S. Until then it is a second card, 2C.

A box on a card's own body does not count either. The two large pips of a 2
(and the one of an ace) are sometimes read as a corner index of that rank. A
box of the card's rank lying between its two corners, on the middle half of
the line between them, is a box on the card and joins it, whatever suit it
reads; a card of another rank fanned over it is not touched. If that box was
confirmed before the card's second corner and placed as a copy, it is folded
back into the card as soon as both corners show, and prints as `merged`.

A second copy placed within `SAME_CARD_DISTANCE` of a card of its name is
held: it gets its number but stays out of the count, and its tag shows a
magenta `?` after its name. It is counted once both cards have been seen
together for `COPY_HOLD_SECONDS` (1.5 s), so one card whose corner is read twice
for a moment is not counted twice. If the first copy is removed or renamed
meanwhile, the held copy takes over its count, and the running count does not
change. No other card's count passes to a held copy. A copy
placed after every copy of its name was counted is not held: it is a
`duplicate` at once. `COPY_HOLD_SECONDS = 0` counts every copy at once.

### Setting up the camera

**Placement**

- Mount the camera directly overhead, pointing straight down, so every card is
  the same size and roughly upright. A phone arm, a ring-light stand with a phone
  clamp, or a tripod with a horizontal arm all work.
- Fill the frame with the playing area. The corner indices need to be at least
  about 20 pixels tall in the image; at 1080p that means the camera roughly 50 to
  80 cm above a small table.
- Light the table evenly. Avoid a bright lamp reflecting off the cards (glare
  hides the index, and no preprocessing brings it back) and strong shadows from
  your hands. For a dim room see [Dim or washed-out tables](#dim-or-washed-out-tables).
- Keep the camera still. Bumping it moves every card at once, and the tracker
  may count them as new cards.
- The dealer's side of the table should be at the top of the picture. If the
  camera is mounted sideways or upside down, press `>` (clockwise) or `<`
  (anticlockwise) to turn the view a quarter turn at a time, instead of
  remounting it. Detection, zones, tags, and frames saved with `S` all use the
  turned picture. The message names the value to keep it, for example
  `CAMERA_ROTATION = 90`; set that in `settings.py` (0, 90, 180, or 270) so the
  reader starts there. Turn before dealing: cards already on the table turn
  with the view and keep their numbers, but the zones are reloaded for the new
  shape. Saved zones are stored as fractions of the picture, so after a
  90-degree turn a saved layout may need a quick re-edit with `E`.

**iPhone as a wireless webcam (Continuity Camera)**

1. iPhone XR or newer on iOS 16+, signed into the same Apple ID as the Mac, with
   Wi-Fi and Bluetooth on for both.
2. On the iPhone: Settings > General > AirPlay & Continuity > Continuity Camera on.
3. Mount the phone with the rear camera facing the table, lock its screen, and
   keep it still and near the Mac. It switches into webcam mode on its own.
4. Run `python read.py --list-cameras` to see a snapshot from every camera with
   its number, then `python read.py --source <number>`. OpenCV usually numbers the
   iPhone 0 and the built-in camera 1, but this can change when the phone
   disconnects (unlocked, picked up, or idle) and reconnects. Then set
   `CAMERA_SOURCE` in `settings.py` so plain `python read.py` uses it.
5. Keep the phone on a charger. If the wireless feed stutters, plug it into the
   Mac with a cable; it works the same way.

**Camera permission (macOS).** The first time, macOS asks whether Terminal or
VS Code may use the camera. If you missed it, the page's video stays black: allow it
under System Settings > Privacy & Security > Camera, then restart the terminal.

**Sony a6700 (for a full table)**

- Connect it through an HDMI capture card. Turn on clean HDMI output (no
  on-screen menus) and turn off auto power-off.
- Set exposure, white balance, and focus to manual so the image does not drift
  when hands move through the frame.
- Pass the capture card's number as `--source`, and set `CAMERA_WIDTH` and
  `CAMERA_HEIGHT` in `settings.py` if it does not default to the resolution you want.
- At 4K over a whole table, raise `INPUT_SIZE` to 1600 or more so the corner
  indices stay readable. It is slower; check the fps in the bottom bar.

#### Camera disconnects

If a live camera sends no new frame for two seconds (a cable pulled, a capture
card losing power, the iPhone unlocked or picked up), the video keeps the last
frame and shows `no signal: press C to reconnect`. The terminal prints
`no signal from source ...`. While there is no signal nothing is detected, so
the cards, the round, and the count stay as they were. The tracker's clock
stops too, so no card is hidden or removed, and no round ends, for the time the
signal was lost.

Fix the cable or wake the phone, then press `C`. The reader releases the camera
and opens the same `--source` again at the same width and height. The terminal
and the page say whether it worked; if not, press `C` again. A camera can
open and still send no picture: the no-signal message then stays until a new
frame arrives, and `C` can be pressed again. `C` never
switches to another camera number; `Shift+C` does (see below). If the numbers
have changed (an iPhone joining or leaving can swap them), press `Shift+C` until
the right picture shows, or quit and run `python read.py --list-cameras`.
A recorded video never shows no signal; it simply ends.

#### Switching cameras

Press `Shift+C` to switch to the next camera number that opens, counting up
from the one in use to 5 and then from 0. On the page, `Next` in Settings
does the same, and the `Camera` buttons there switch straight to the number chosen.
The bottom bar names the camera in use (`cam 1`), and the terminal prints
`switched to camera 1 at 1920x1080`.

- The new camera is opened before the old one is let go. If it does not open,
  the old one keeps running and the page flashes `camera 3 not found`, or
  `no other camera found` when `Shift+C` finds none.
- Each number that does not open pauses the video for a moment while it is tried.
- A switch starts a new round, as `R` does. The count is kept, and cards
  already counted are not counted again when the new camera sees them.
- A camera of another resolution gets the zones saved for the player count at
  its size (zones are saved as fractions of the frame), else the template.
  `CAMERA_WIDTH`, `CAMERA_HEIGHT`, and the view's turn (`< >`) carry over.
- The next start uses `--source` (or `CAMERA_SOURCE`) again. Set it to the
  camera number you settled on.
- A recorded video (`--source clip.mp4`) has no other cameras: `Shift+C` only
  flashes, and the camera buttons in Settings are greyed out.

#### Dim or washed-out tables

The reader can adjust each frame's contrast before the detector sees it
(`cardReader/preprocess.py`). Press `P` to try each mode live; the bottom bar
names the mode and its cost in milliseconds. The reader starts in `auto`
(`PREPROCESS` in `settings.py`); `--preprocess off` starts it in another mode.

| Mode | What it does | Benchmark verdict ([results](results.md#preprocessing-for-dim-and-bright-light)) |
|---|---|---|
| `off` | nothing; the frame goes to the detector as the camera sent it | best on a brightened picture, but loses many corners in a dim room |
| `gamma` | lifts the shadows with `PREPROCESS_BRIGHTEN_GAMMA` (0.6), through a lookup table | best in a dim room; costs corners on a bright picture |
| `clahe` | stretches contrast locally, tile by tile (contrast-limited adaptive histogram equalisation), on lightness only so colours do not shift | worse than `off` at every brightness except a very hazy picture; kept only to try by eye |
| `auto` (default) | measures the frame's mean grey level (0 to 255): below `PREPROCESS_DARK_BELOW` (110) it brightens with `PREPROCESS_BRIGHTEN_GAMMA`, above `PREPROCESS_BRIGHT_ABOVE` (190) it darkens with `PREPROCESS_DARKEN_GAMMA` (1.4), in between it leaves the frame alone | close to `gamma` in the dark, close to `off` in good light, and slightly ahead of `off` on an overlit table |

On an overlit table no mode helps much. Where the light clips the white of
the card, the index fades into it and no filter brings it back. A percentile
contrast stretch and a highlight-only tone curve were benchmarked and removed:
both were worse than `auto` overall (see
[Bright, overlit light](results.md#bright-overlit-light)).

At 1920×1080 on the development Mac (Apple silicon), `gamma` costs about
0.1 ms per frame, `clahe` about 2 ms, and `auto` 0.05 ms when it leaves the
frame alone, about 0.2 ms when it applies a gamma. The detector takes far longer.

To check a mode against the real validation photos under several kinds of
light, run `python benchmark.py` (a quick run: `python benchmark.py --limit 20`).
It needs `data/dataset/realVal.yaml` from `python train.py --rebuild`, or
`--data` pointing at one. It prints, per light level and mode, how many
labelled corner indices were found and named right, the extra boxes, and the
milliseconds spent preprocessing and detecting. A level is a gamma (`3.5` very
dark, `1` unchanged, `0.6` brighter), `gain1.6` or `gain2.2` (overexposed, with
the highlights clipped to white), or `flat0.55` or `flat0.35` (hazy, low contrast).
`--levels 1 gain2.2 flat0.35`, `--modes off auto`, `--imgsz 1024` and
`--csv bench.csv` narrow or record a run. The full run takes about 11 minutes
on a CPU; the results are in [results.md](results.md#preprocessing-for-dim-and-bright-light).

The video shows the preprocessed frame, so you see what the detector sees.
Press `Shift+V` to compare with the raw camera frame; the bottom bar then says
`showing raw`. The detector always gets the preprocessed frame, and `S` always
saves the raw one, so saved frames stay true to the camera for labelling.

**Glare cannot be fixed in software.** Where a lamp reflects off a card, the
sensor is saturated: those pixels are pure white and hold no trace of the
index. Darkening them only gives grey. Move the light or angle the camera
instead (see Placement above).

### Seats, hands, and the count

**Seats.** The layout is fixed and only depends on the number of players: the
dealer strip across the top of the image and the player seats on an arc below
it, P1 on the left. Press `1` to `5` to change the number of seats at any time.
Each card belongs to the seat its centre lies in: the midpoint of its two
corner indices once both have been seen, else the one corner seen so far. A
card outside every seat is listed as OTHER. Point the camera so the dealer's side of the table is
at the top of the image.

**Adjusting the zones.** If the template does not fit your table, press `E`.
Every zone gets a white handle on each corner and a yellow `+` at the middle of
each edge. Drag on the page's video to edit them:

| Mouse | Effect |
|---|---|
| drag a corner handle | moves that corner anywhere; the others stay put |
| drag a `+` | adds a corner there and moves it, so a zone can follow a curved or angled seat (a click without dragging adds nothing) |
| right-click a corner | removes it (a zone keeps at least 3 corners) |
| drag inside a zone | moves the whole zone, keeping its shape |
| right-click inside a zone | resets it to the template shape, removing added corners |

A click grabs the nearest handle within reach, which is a little wider than the
drawn handle. A drag past the frame edge stops at the edge.

**On the browser page.** Start with `E` or the pencil
`Edit zones` button on the Stream bar. While editing, the button is yellow
and reads `Save zones`. The video gets a yellow outline and a crosshair
pointer, and a strip under it lists the mouse controls. A drag works at every
Stream size and with the view turned. A finger drag works the same on a
tablet. The page draws the zone being dragged in yellow at once. The video
catches up a frame or two later, and the yellow preview then disappears.
What the reader shows, and saves, is the result. A right-click is not
previewed; the video shows it a frame later.

Press `E` again to save and lock. Layouts are saved to `data/seats.json`, **one
per player count**, and work at any camera resolution:

- Pressing `1` to `5` brings back your saved layout for that count, or the
  template if you never saved one. Layouts saved for 6 or 7 players by an
  older version stay in the file but are no longer loaded.
- At start-up the reader opens the player count you saved last, with its layout.
  `--players 3` starts with 3 players instead (their saved layout, or the template).
- With nothing saved yet, it starts with `PLAYERS` from `settings.py` (5).
- Delete `data/seats.json` to forget every saved layout.

Cards keep being read while you edit, and each card's seat follows the zones as you move them.
While editing, the detector runs on one frame in three (`EDIT_DETECT_EVERY` in
`read.py`), so the video keeps up with a drag even when detection is slow.

**Hands.** Each seat's cards make one hand. Aces count 11 unless that busts,
then 1. Face-down cards are left out of the total and shown as `+1 hidden`.

**Split hands.** A player holding a pair can split it into two hands with
`Shift+1` to `Shift+5` (P1 to P5) or the page's `Split` button. The seat must
hold exactly two cards, both face up and of equal value; anything else is refused
with a message and nothing changes. The seat then shows two lines, its name
followed by `1` and `2`; hand 1 starts from the card further left in the image.
Every later card in the seat joins the hand whose first card lies nearest. Each
hand has its own total and [tip](#tips).

- The same key or the `Join` button makes one hand again.
- `R`, `X`, `Shift+R`, a new player count, and the end of a round clear every split.
- Taking either of the two first cards off the table makes the seat one hand again.
- The terminal prints one line per split or join, such as
  `--- P1 split: 8S | 8H ---`. The `--log` CSV is unchanged: every card keeps
  the seat id (`P1`), so `evaluate.py` scores the seat as one hand.
- A split hand that receives another pair cannot split again.

**Hand results.** Each player hand that held two or more cards in a round is
recorded when the round closes, with the last settled result the Hands section
showed for it: `WIN`, `PUSH`, `LOSE`, a blackjack, or a bust. A hand on 21 before
the dealer finishes has not settled yet. The chip after each seat's name under
Hands sums the shoe's closed rounds: `4-1-3 +1.5` is 4 wins, 1 push, 3 losses, and
a net of +1.5 units on a flat bet of one unit per hand (a win +1, a blackjack
+1.5, a push 0, a loss or bust −1, each doubled for a hand marked with the
`Double` toggle). A blackjack counts as a win and a bust as a loss. Hover over the
chip for the breakdown, such as `4 wins (1 blackjack), 1 push, 3 losses (1 bust),
1 unsettled, net +1.5 units`. A hand that never settled is counted as unsettled
and adds nothing. A seat with no recorded hand shows no chip. A split seat shows
its chip once, on line 1, and each of its parts counts as a hand of its own.

- A hand's result freezes the moment the reader removes one of its cards, or any
  dealer card, from the table (a card hidden for `HIDDEN_SECONDS`): the dealer is
  collecting it, and whatever the hand had settled stands. So a dealer who sweeps
  the cards one at a time leaves every result as it was. `Undo` and `Merge`
  remove nothing, so a hand they change settles again.
- Once a seat is split, only its two parts record. If one part's first card is
  taken away the seat shows one line again, and that line records nothing more:
  no result and no play. If neither part drew a card, the seat records one
  unsettled hand for its pair, scored on the split alone.
  `Join` drops the parts, and the seat records as one hand again.
- `Rescan` reads the round again from scratch, so it drops the open round's
  results and `Double` marks. Its hands still count, a hand already collected
  included, and settle again from the cards read anew; a collected hand stays
  unsettled. A seat read again records what was read, so a split marked on a
  misread pair gives way to the one hand the rescan finds; a split part already
  collected, or being collected with all its cards hidden, still counts, unsettled,
  beside the hand read again. A part that lost only a drawn card is the hand read
  again, and counts once. Rescan clears every split, so a split seat's cards
  come back as one line. If a hand of the split had drawn, then once that line
  has held both cards the split started from and a card drawn besides (even a
  draw the rescan reads differently), it is neither settled nor scored, not even
  for what it showed while some cards were still being read again or as the
  dealer collects them, and both parts count, unsettled. A card collected from
  that line collects the hand it came from, and so does picking up a hand whose
  cards are all still hidden; that hand still counts if a later Rescan reads the
  other hand alone. `Undo` or `Merge` taking back one of its cards, or the reader
  correcting one of the two starting cards to another rank, has the line read
  again; a starting card corrected only in suit (still a pair), or a drawn card
  corrected, changes nothing. Once the starting card of a split hand was
  collected before a Rescan, the other hand is read as itself, even if it drew a
  card of the collected hand's starting rank; a drawn card collected first
  leaves both starting cards, so the line is still the split. Each Rescan decides this afresh, so a later one that
  corrects a first card records the one hand it reads. A line holding only the
  pair, or a pair whose split had not drawn, plays as the pair: its tip shows, it
  may double, and splitting it again is scored against that tip. But if the
  split's drawn cards were collected before the Rescan, removed or picked up and
  still hidden, the two starting cards left behind are still the split: both
  hands count, unsettled, and the pair is not a new hand. `New round` and the
  end of a round record them, and `New shoe` and Start game clear the shoe's record.
- A hand collected before the dealer finishes keeps whatever it had settled when
  it froze. A bust or a blackjack is settled at once, so a busted hand taken away
  early still records its bust and counts −1 unit. Only a hand with no settled
  result when it froze, such as a standing 17 collected before the dealer's
  final card, is recorded as unsettled.
- Known limits: a card picked up and put back after `HIDDEN_SECONDS` is a new
  card to the reader, so a hand it rejoins has no past; the results assume the
  `settings.py` timings and a camera that stays put through the round.

**Tips followed.** Each hand's plays are scored against the [tip](#tips) the
page last showed for its cards, so the True Count section can say whether following
the tips paid: `Tips followed on 11 of 14 hands (79%)`, then `followed: +2 units
· ignored: −2 units`. A hand is scored once it makes a decision while a tip is
showing; it followed the tips when every scored decision matched them. The
decisions are:

- another card landing on the hand is a hit, or a double when the hand held two
  cards and its `Double` toggle is on (marking or unmarking a three-card hand
  rescores that card as a double or a hit);
- splitting the seat is a split, which both parts inherit before their own plays;
- keeping the same cards until the round closes, or until the hand is
  collected, is a stand.

A hand that is bust, blackjack, or 21 decides nothing more, and a decision made
while no tip was showing is not scored (a hand of one card, a face-down card, or
no dealer card up). A tip covers only the cards it was shown for: when a hand's
line goes (a split part whose first card is collected) or drops to one card
(`Undo`), its tip goes too, so no stand is scored against it. The hand keeps its
result and the decisions already scored. Unsettled hands count toward the share but add no units. The
tips are those a page has drawn: the page tells the reader each tip it shows. A
headless run with `--no-display` shows none and scores no play, and neither is a
hand scored whose cards never had a tip drawn. Closing the page does not forget a
tip already drawn: a hand still holding the cards it was drawn for is scored
against it, so a stand when the table is swept, or the next card, still counts.
`New shoe` and Start game clear the figures; `Rescan` drops the open round's.

**Counting systems.** Every face card adds its value to the running count once
per shoe. The reader starts on `COUNT_SYSTEM` in `settings.py` (`"hi_lo"`,
`"hi_opt_ii"`, or `"uston_apc"`), and the `Count` buttons in the page's Settings switch it
live. Each system sums to zero over a deck:

| Cards | Hi-Lo | Hi-Opt II | Uston APC |
|---|---|---|---|
| 2 | +1 | +1 | +1 |
| 3 | +1 | +1 | +2 |
| 4 | +1 | +2 | +2 |
| 5 | +1 | +2 | +3 |
| 6 | +1 | +1 | +2 |
| 7 | 0 | +1 | +2 |
| 8 | 0 | 0 | +1 |
| 9 | 0 | 0 | -1 |
| 10, J, Q, K | -1 | -2 | -3 |
| A | -1 | 0 | 0 |

The true count is the running count divided by the decks still to be dealt
(Hi-Lo, Hi-Opt II) or the half-decks (Uston APC). In Hi-Lo a running count of
+4 with half the deck left is a true count of +8; in Uston APC the same +4 is a
true count of +4, since half a deck is one half-deck. Hi-Opt II and Uston APC
count aces as 0, and the reader does not adjust for them; the Shoe section shows the
aces left instead. A positive
true count means the remaining cards are rich in high cards (tens and aces),
which helps the player. A negative one means low cards are left, which helps
the dealer.

- **Cards left** is 52 per deck in the shoe (see [Decks in the shoe](#decks-in-the-shoe))
  minus the face cards seen: the unseen copies, one per card per deck. It is
  the same figure everywhere: the Shoe section's `Left`, the sum of the Cards Left
  grid's right-hand column, the terminal, and the pool
  the odds draw from. Face-down cards that were dealt and never turned up (swept
  away face down, for example) stay in it, since any of them could be any unseen
  card. The terminal names them (`, 2 face down`); the page does not. They do
  not change the running count.
- **The true count's decks left** leaves those face-down cards out: they are gone
  from the shoe. With 99 unseen and 2 face down, it divides by 97 cards. Hovering
  the true count shows this divisor in decks to one decimal (97 cards:
  `1.9 decks left`; `3.7 half-decks` in Uston APC), and the Shoe section's
  penetration bar counts every card not among those 97 as dealt, against the cut
  card at `CUT_CARD` in `settings.py`.
- Face-down cards are counted when they are turned up, and then stop being
  "never turned up". A face-down card still on the table when you press `R`
  (new round, lowercase r) gets a new number, but is not counted as face down a
  second time. Nor is one picked up and put back near where it was in the same
  round (see Hidden too long below), or one that was on the table as the round
  began and is read again after `X` (rescan). `Shift+R` (new shoe) resets all of this.
- **Decks left never drops below a quarter deck** (13 cards, which is half a
  half-deck for Uston APC). Near the end of the deck, dividing by a sliver of a
  deck would make the true count huge: in Hi-Lo, with one card left and a
  running count of -1 it reads -4, not -52.

#### What the count's words mean

The house starts ahead: with basic strategy and the usual rules it keeps about
half a percent of each bet. Each point of Hi-Lo true count moves roughly half a
percent towards the player. So the player has the edge only from about +1 up,
not from just above 0. These are rules of thumb; the exact point depends on the
table's rules and the number of decks. The words under the true count follow
that:

| True count | Words | Colour |
|---|---|---|
| below 0 | `Low cards left · favours dealer` | red |
| 0 | `Even deck · house still ahead` | amber |
| above 0, below the player's edge | `High cards left · house still ahead` | amber |
| at or above the player's edge | `High cards left · favours player` | green |

The player's edge starts at +1 in Hi-Lo, +2 in Hi-Opt II (its points are about
twice as big), and +1.5 in Uston APC (counted per half-deck). These values are
`player_edge_at` in `cardReader/blackjack.py`. The empty seats' bet tip asks
for more than an edge, so it says `Bet more` only from +2 in Hi-Lo, +4 in Hi-Opt
II, and +3 in Uston APC (see [Tips](#tips)).

### Tips

The [browser dashboard](#browser-dashboard) ends each player seat's line with a
tip, a coloured pill: amber for hit, green for stand, blue for double, purple
for split.

**Plays.** `cardReader/tips.py` works out what each play is worth on average,
in bets, against the unseen cards (the same cards the odds use):

- **Stand**: the chance to win minus the chance to lose against the dealer's
  finals, played out from the dealer's cards.
- **Hit**: one card drawn from the unseen cards, then the better of standing
  and hitting again; a bust loses the bet. The dealer's finals are not worked
  out again for the cards the player draws, which keeps it quick.
- **Double**: twice the value of one card, then standing. Two cards only.

A dealer with a card face down has checked for blackjack before you play, so the
values leave a dealer blackjack out. The tip is the play worth most. How far it is
ahead of the next best play sets its tone:

| Lead over the next best play | Pill | Example |
|---|---|---|
| 0.10 of a bet or more | firm: filled, bold capitals, a full stop | `STAND.` |
| 0.03 to 0.10 | normal: filled, sentence case | `Hit` |
| under 0.03 | close: outlined in the play's colour | `Close: hit` |

The small number beside the pill is that lead in hundredths of a bet (`+12`).
Hovering over the pill gives it in words: `stand +0.12 over hit, against 99
unseen cards`.

**Split and the fallback.** Splitting has no value here. When basic strategy
(below) says split, the tip is `Split`, normal, with no number. When the unseen
cards cannot play the dealer out (near the end of the shoe), the tip is the basic
strategy play, normal, with no number; its hover says so.

There is no tip when the hand has a face-down card, fewer than two cards, is bust
or is a blackjack, or when the dealer has no face-up card. The dealer's line and
loose cards (OTHER) never get one. After a split each hand gets its own tip.
Resplitting is not allowed, so a split hand never shows `split`.

**Bet tips.** An empty player seat shows a bet tip from the true count, before
the deal:

| Counting system | `Bet more` (green) at or above | `Bet less` (red) at or below |
|---|---|---|
| Hi-Lo | +2 | -1 |
| Hi-Opt II | +4 | -2 |
| Uston APC (per half-deck) | +3 | -2 |

At double either threshold the tip is firm: `BET MORE.` or `BET LESS.`.
Between them it reads `Bet flat` (grey). The thresholds are starting values,
kept as `bet_more_at` and `bet_less_at` on each system in `cardReader/blackjack.py`.

### Basic strategy

`cardReader/strategy.py` gives the basic strategy play for a player hand against
the dealer's up card: `hit`, `stand`, `double` or `split`. Tips use it for
splits and as the fallback. The up card is the dealer's first face-up card. A
split hand's second pair is played as its hard or soft total (8, 8 is hard 16,
A, A is soft 12, always hit). Split aces get the ordinary tables, with no stop
after one card.

The table is the common multi-deck one, with these rules:

- The dealer stands on soft 17.
- Double on any first two cards. With three or more cards, `D` becomes hit and
  `Ds` becomes stand.
- Double after a split is allowed.
- No surrender.

`H` hit, `S` stand, `P` split, `D` double (else hit), `Ds` double (else stand).

**Hard totals**

| Player | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | A |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 or less | H | H | H | H | H | H | H | H | H | H |
| 9 | H | D | D | D | D | H | H | H | H | H |
| 10 | D | D | D | D | D | D | D | D | H | H |
| 11 | D | D | D | D | D | D | D | D | D | H |
| 12 | H | H | S | S | S | H | H | H | H | H |
| 13 to 16 | S | S | S | S | S | H | H | H | H | H |
| 17 or more | S | S | S | S | S | S | S | S | S | S |

**Soft totals** (an ace counted as 11)

| Player | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | A |
|---|---|---|---|---|---|---|---|---|---|---|
| A,2 and A,3 (13, 14) | H | H | H | D | D | H | H | H | H | H |
| A,4 and A,5 (15, 16) | H | H | D | D | D | H | H | H | H | H |
| A,6 (17) | H | D | D | D | D | H | H | H | H | H |
| A,7 (18) | S | Ds | Ds | Ds | Ds | S | S | H | H | H |
| A,8 or more (19 to 21) | S | S | S | S | S | S | S | S | S | S |

**Pairs** (two cards of the same value, so J,Q is a pair of tens)

| Player | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | A |
|---|---|---|---|---|---|---|---|---|---|---|
| 2,2 and 3,3 | P | P | P | P | P | P | H | H | H | H |
| 4,4 | H | H | H | P | P | H | H | H | H | H |
| 5,5 | D | D | D | D | D | D | D | D | H | H |
| 6,6 | P | P | P | P | P | H | H | H | H | H |
| 7,7 | P | P | P | P | P | P | H | H | H | H |
| 8,8 and A,A | P | P | P | P | P | P | P | P | P | P |
| 9,9 | P | P | P | P | P | S | P | P | S | S |
| 10,10 | S | S | S | S | S | S | S | S | S | S |

The count can hold one to three decks, and this table is the multi-deck one. The two
differ in a handful of close plays, such as hard 11 against an ace, which
doubles in single deck.

### Rules the tracker assumes

- **A card is only confirmed when it passes every check** (all in `settings.py`):

  | Check | Setting | Stops |
  |---|---|---|
  | seen for `CONFIRM_SECONDS` of the last `CONFIRM_WINDOW_SECONDS` | 0.5 s of 0.7 s | flickering detections adding up over time |
  | the rank of its most common name has `CONFIRM_AGREEMENT` of all reads | 80% | a card being counted under a disputed rank |
  | the model's average confidence is at least `CONFIRM_CONFIDENCE` | 0.7 | weak, borderline detections |
  | the corner moved less than `STILL_DISTANCE` over those frames | 0.6% of the width | a card being counted while it is still being slid |

  With the defaults a real card is confirmed about 0.5 s after it settles, at
  any frame rate: each sighting counts for the time since the frame before it.
  Reads split between suits of one rank (10H and 10D) agree, since the suit
  changes neither the hand nor the count; the card shows its most common name.
- **One deck (`DECKS` = 1).** Two sightings of the same face are the same card. This merges a
  card's corner indices, stops a stray misread from adding a duplicate, and means
  a card is counted once per shoe even if it leaves and comes back. A new card
  under a name counted in an earlier round prints as `duplicate`.
- **A second box on one corner is that corner.** A sighting within half a
  `MATCH_DISTANCE` (about 29 px at 1920 wide) of a card's corner joins that
  card whatever name it reads, with any number of decks.
- **Two or three decks.** Two sightings of the same face are the same card only
  within `SAME_CARD_DISTANCE` of each other (12% of the frame width, 1.2
  times the diagonal of the face-down cards seen, or 1.35 card spans, whichever
  is more); farther apart they are two copies. A card has two corner indices, so it joins at most
  two such sightings in view: a third one close by is a second copy, and two of
  a card fanned in one hand stay two cards. A hole card turned over still joins
  its own card. These rules keep one physical card from being counted twice:

  | Rule | A new sighting joins | Stops |
  |---|---|---|
  | Same corner | the card with a sighting within half a `MATCH_DISTANCE`, whatever name it reads | a second box, or a misread box, on one corner becoming a copy |
  | On the card | a card of its rank showing both corners, when it lies on the card's body: between a quarter and three quarters of the way along the line between the corners and within 15% of that length to either side | a box on a card's pips (a 2's two large pips read as an index) becoming a copy |
  | Stale tracks | a card whose corner was lost: a sighting that missed this frame no longer counts toward the two | a corner picked up again after a nudge becoming a copy |
  | Out of sight | a card of its name that is covered, or missed on every corner this frame, at any distance, if it was last seen before the new sighting first appeared | a card slid or moved across the table becoming a copy |
  | Corner span | a card of its name showing one corner only if it lies about a corner span from it (within a third either way) and, when the boxes carry a glyph angle, where that corner's glyph points; otherwise it is placed as a second copy | a second copy fanned over, or lying beside, a card whose far corner is covered being folded into it |
  | Other suit | a card of its rank reading another suit, showing one corner, about a corner span away; the card keeps its name | one corner read as the wrong suit for good being counted as a card of its own |
  | Read twice | on a rename: the card of its new name it would have joined under that name; the card placed later is folded into the first and prints as `merged` | a corner misread for a moment, then corrected, staying a second card |

  The corner span is the distance between a card's two corner indices. The
  reader measures it from cards seen with both corners in view, and from any
  name that shows exactly two boxes on a frame, which is nearly always one
  card's two corners. That takes under a second of play at any deck count.
  Once the cards themselves have given enough spans, the
  two-box names no longer count, so two copies of a card each showing one
  corner cannot mislead it. With a tilted camera the cards nearer it look
  bigger; when the spans measured across the table say so, the reader expects
  bigger cards there. A
  deck profile calibrated for your deck (see [Deck profiles](#deck-profiles))
  knows it from the first boxes; spans measured on the table overrule a profile
  that does not fit. The corner span rule allows a third either way for a
  tilted camera. The other-suit rule waits for the measured span. With two or
  three decks, the reader decides which corners belong together for all new
  corners at once: it scores every possible pair on how near a card's span
  apart they are, whether their boxes are the same size, whether they came into
  view together (a card being dealt), and whether they agree on the suit, and
  picks the best set of pairs in which no corner is used twice. Two copies of a
  card dealt side by side, or three in a row, keep their own corners. When two
  pairings are almost equally good, it waits up to half a second for more
  frames. The weights are `ASSOCIATION_WEIGHTS` in `settings.py`. A revealed
  hole card is never folded into a neighbour. The on-the-card rule also works the other
  way round: a card whose every corner lies on the body of a card of its rank
  showing both corners was a box on that card's pips, confirmed before the
  card's second corner and placed as a copy; it is folded into the card and
  prints as `merged`, held or counted. A card showing two boxes takes a third
  when one of the two lies between the other and the new one: the pip came
  into view before the corner. Once the span is known, both of these also
  need the card's corners to be about a span apart, so a copy of the same
  rank fanned along a card's diagonal, whose far corner lands well beyond a
  span, stays a card of its own. Copies fanned 50 px apart stay apart. The
  cost: beside a card already showing both corners, a stray misread of its
  name can place a phantom copy, once it passes the confirmation checks. A
  card is never in two places, so a second copy that appeared while the first
  was still in view stays a card of its own, even if the first is covered the
  moment the copy is confirmed.
  A second copy within `SAME_CARD_DISTANCE` of a card of its name is held:
  numbered, printed as `held`, tagged with a magenta `?`, and left out of the
  count until both are seen together for `COPY_HOLD_SECONDS` (1.5 s),
  when it prints as `counted`. If the first copy is removed or renamed first, the
  held copy takes over its count. A rescan or the end of the round drops a held copy like
  any other card of the round; a card renamed beside a card of its new name is
  held as a card placed there would be.
  Each card is counted once per deck, and one more copy prints as `duplicate`
  (see [Decks in the shoe](#decks-in-the-shoe)).
- **Covered is not removed, at first.** A card that disappears for
  `DROP_SECONDS` (1 s) becomes hidden: it keeps its number, stays in its hand, and is not
  counted again when it reappears. A face card is recognised by its name anywhere
  on the table, a face-down card by reappearing near where it was.
- **Hidden too long is removed.** A card that stays hidden for
  `HIDDEN_SECONDS` (5 s) was picked up, like a hand the dealer collects mid-round. It
  leaves the round and its hand, and prints as `removed`, but stays in the count.
  Its number is never given to another card. If it comes back later it is placed
  under a new number and is not counted again. A face-down card that comes back
  this way in the same round, within three `MATCH_DISTANCE`s of where it was, is
  not counted as face down a second time; farther away, or in a later round, it is
  another face-down card. `HIDDEN_SECONDS = 0` removes a
  card as soon as it is hidden.
- **The round ends when the table is cleared.** If no card is visible for
  `ROUND_END_SECONDS` (3 s), the round is over and numbering
  restarts. This holds when every card was removed first. A hand briefly
  covering the whole table does not end it. `R` ends a round immediately.
- **Every face-down card is a separate card.**
- **A card's name can change, its number cannot.** The name is a vote over the
  reads in the last `LABEL_WINDOW_SECONDS` (1.5 s). A misread that corrects itself is
  renamed in place, and prints as `renamed`. The count follows the new name, and
  a name stays counted while any card of the round still holds it. A change of
  suit alone needs two thirds of the reads, so a card whose two corners read
  two suits keeps one name instead of flipping whenever a corner is missed;
  the suit changes neither the hand nor the count.
- **A hole card turned face up keeps its number.** The face-down box is drawn
  around the whole card, but the face-up boxes are its corner indices, away from
  the centre. A new face-up corner that is not near any card yet joins the nearest
  face-down card within 3 match distances that is out of sight this frame, and
  that card is renamed from `BACK` to its name. A face-down card still in view is
  never taken, so two face-down cards side by side keep their own numbers when
  they are turned over one after the other. No second phantom card is added.

## Scoring a recorded run

`evaluate.py` checks the whole reader, not only the detector: placement order,
names, and the count. Record a video, write down the cards dealt, then:

```bash
python read.py --source round1.mp4 --log round1.csv --no-display
python evaluate.py --log round1.csv --expected round1Expected.csv
```

The expected file is a CSV with one row per card, in the order placed. `round`
counts from 1 and `order` restarts at 1 each round. `seat` is optional. A card
left face down is written as `BACK`.

```
round,order,card,seat
1,1,10H,P1
1,2,6C,P2
1,3,KS,dealer
2,1,4D,P1
```

The report:

```
cards: 4 expected, 4 placed
matched: 4 (3 right name, 1 wrong name: 1 wrong suit, 0 wrong rank)
missed: 0
extra: 0
wrong seat: 0 (listed, not counted as errors)
running count: read +0, expected +0, difference +0

round 1 #3: expected KS, read KH (wrong suit)
```

- Rounds in the log end at each `round_over`. Pressing `R` logs nothing, so a
  card placed under a number already used in the round also starts a new one.
- Pressing `X` logs a `rescan` row. The cards of the round in progress are
  dropped, and the cards read after it are scored as that same round. Before
  the round's first card, `X` logs nothing, so the round `R` just ended is kept.
- A renamed card is scored under its last name.
- Cards are matched by round and number. A missed card shifts the numbers after
  it, so the rest of that round shows as wrong names.
- Use one shoe per log. `Shift+R` resets the logged running count.
- The expected running count is Hi-Lo. The log records the running count in
  the system the reader counts in, so record a run to score with Hi-Lo.
- The exit code is 1 only when a file is missing or has a bad row, not when cards disagree.
- `U` logs an `undo` row with the card's number. That card is scored as never
  placed, and the numbers after it close up.
- A merge logs a `merge` row: the number of the card folded in, with the number
  of the card it joined in the `card` column. The card folded in is dropped, so
  the card it joined stands for both, and the numbers after it close up.
- A round whose every card was undone is not scored.
- `held` and `counted` rows are left out of the score. A held copy was placed,
  so it is scored like any other card.

### Measuring double counting with two decks

With two or three decks, one physical card counted twice shows as an `extra`
card. Score a recorded two-deck clip before and after a tracker change to see
whether the change helps.

1. Set `DECKS = 2` in `settings.py`.
2. Record a clip of a few rounds. Include what tends to split one card into
   two: two copies of one card fanned in a hand, a card nudged or slid across
   the table, and a hand passing over the cards.
3. Read it with a log:

   ```bash
   python read.py --source twoDecks.mp4 --log twoDecks.csv --no-display
   ```

4. Write `twoDecksExpected.csv` with one row per card really dealt, in the
   order placed, as above. Both copies of a card dealt twice get a row.
5. Score it:

   ```bash
   python evaluate.py --log twoDecks.csv --expected twoDecksExpected.csv
   ```

6. Read the `extra` line first: how many more cards the reader placed in a
   round than were dealt, most often one card read twice. Cards are matched by
   number, so a card read twice also shifts the numbers after it: the rest of
   that round shows as wrong names, and the last number as the extra. Look in
   the log for the first card of that round placed twice under one name. The
   running count line shows how much the extras moved the count. A `held` row
   for that card, with no `counted` row after it, means the hold kept it out of
   the count. A `merge` row with no `undo` or key press behind it is the
   reader's own: a card placed under a misread name and folded back into its
   card once the name corrected itself (`merged` in the terminal). It is not
   an extra; the card before it, placed under the wrong name, shows what the
   corner read at first.
7. To see where the spare tracks come from, play the clip again without
   `--no-display` and press `G`. Thin grey boxes are detections not yet matched
   to a card. A grey box that stays on a corner next to a confirmed card is a
   second track forming there. A box scoring below `CONFIDENCE` that matches no
   track is not drawn: it cannot start one.

Use the same clip and expected file for every comparison. A change that lowers
`extra` without raising `missed` is a gain.

### Replaying recorded detections

`read.py --record` saves what the detector saw, so the tracker can be rerun
without the model. That makes tracker changes cheap to compare: record a clip
once, then replay it before and after the change.

```bash
python read.py --source twoDecks.mp4 --record twoDecks.jsonl --no-display
python replay.py twoDecks.jsonl                    # events, count, and timings
python replay.py twoDecks.jsonl --decks 2          # as if the shoe held 2 decks
python replay.py twoDecks.jsonl --frames 120-180   # what each box became, frame by frame
python replay.py twoDecks.jsonl --log replayed.csv # then score it with evaluate.py
```

- The replay uses `settings.py` as it is now, so a setting changed since the
  recording takes effect.
- Keys and page actions that change tracking are replayed after the frame
  they followed: R, X, U, M, Shift+R, the player count, splits, the deck
  count, and zone edits. Game, camera, and model actions are skipped and
  listed.
- `--frames` prints, for each box: its track, the card that track is bound
  to, the card's seat, and the box its video tag sits on.
- `--shuffle`, `--jitter`, `--drop`, and `--copy LABEL:DX,DY` change the boxes
  to test robustness. `--seed` makes them repeat.
- `python replay.py --scenarios` scores the tracker on scripted scenes with
  known cards. [docs/vision/PHASE_00.md](vision/PHASE_00.md) explains the
  columns and the defects they show.
- `python replay.py --motion` renders a drawn table whose camera is nudged,
  turned, zoomed, tilted or knocked, and replays each scene without and with
  motion compensation. `--only bump` picks one; `--csv` saves the rows.
  `--video DIR` writes the scenes as `.mp4` files instead (`--video-scale 2`
  for 4K), to profile `read.py` on.
- `python replay.py --suite` replays every scene under five perturbations at
  two seeds (540 runs) and lists the runs with any merge, split, identity
  switch, wrong count, wrong seat or misplaced tag.
- `--ablate NAME` switches one component off onto a simpler path, to measure
  what it is worth: `global_matching`, `motion_filter`, `measured_spans`,
  `inventory`, `geometry`, `hysteresis`. It works with a recording, with
  `--scenarios`, and with `--suite`.
- Frame faults: `--skip-frames 0.2` misses whole frames, `--repeat-frames`
  delivers frames twice, `--late 0.3` delays frames, `--seek 2:-1.5` jumps
  back 1.5 s at 2 s, `--speed 2` plays twice as fast, and `--reset 2:round`
  (or `2:shoe`) presses R (or Shift+R) at 2 s.
- `python replay.py --calibration` snaps the calibration template onto one
  card of each camera scene and measures the other cards with it: a check on
  points the fit never saw.

### Weak boxes and `SUSTAIN_CONFIDENCE`

The detector keeps boxes down to `SUSTAIN_CONFIDENCE` (0.4). Only a box scoring
at least `CONFIDENCE` (0.6) can start a track. A weaker box can only keep a
track it lands on seen: the track follows it and does not miss. It adds nothing
to the card's name vote or to the confirmation checks, so a name is still
decided by confident reads. A corner that scores 0.55 for a few frames then
stays one track. Without this it was dropped after `DROP_SECONDS`: the card
turned grey and came back, or its corner started a new track.

To measure it, score one single-deck and one two-deck clip twice with the steps
above. Read them once with `SUSTAIN_CONFIDENCE = CONFIDENCE`, which turns weak
boxes off, and once with the default. Compare the `extra`, `missed`, and
`wrong name` figures, and record them in `docs/results.md`.

## Tuning the reader

All of these are in `settings.py`. Change one at a time and watch the effect.
A value out of range (a fraction above 1, `CONFIRM_SECONDS` larger than
`CONFIRM_WINDOW_SECONDS`, `SUSTAIN_CONFIDENCE` above `CONFIDENCE`, and so on) stops `read.py` at start-up with a message naming it.

| If you see this | Change | Why |
|---|---|---|
| Cards are missed or take a long time to appear | lower `CONFIDENCE` (e.g. 0.6 to 0.5) | less certain boxes can start a track |
| Wrong or phantom cards appear | raise `CONFIDENCE` (e.g. 0.6 to 0.7) | only confident boxes start a track |
| A card sitting still turns grey and comes back, or is placed twice | lower `SUSTAIN_CONFIDENCE` (e.g. 0.4 to 0.3) | weaker boxes keep its track seen |
| A card stays on the table after it was picked up | raise `SUSTAIN_CONFIDENCE` towards `CONFIDENCE`; equal to it turns weak boxes off | fewer stray weak boxes keep a track seen |
| Phantom or wrong cards get confirmed | raise `CONFIRM_CONFIDENCE` (0.7 to 0.8) or `CONFIRM_AGREEMENT` (0.8 to 0.9) | only consistent, confident reads count |
| A flickering detection still gets confirmed | raise `CONFIRM_SECONDS` closer to `CONFIRM_WINDOW_SECONDS` (e.g. 0.6 s of 0.7 s) | it must be seen almost every frame |
| A card is confirmed while still being slid | lower `STILL_DISTANCE` (0.006 to 0.004) | it must be stiller |
| Real cards never get a number | lower `CONFIRM_CONFIDENCE` (to 0.6) or raise `STILL_DISTANCE` (to 0.01, a shaky camera) | a check is too strict for your setup |
| Cards take too long to get their number | lower `CONFIRM_SECONDS` and `CONFIRM_WINDOW_SECONDS` together (e.g. 0.3 s of 0.5 s) | confirms sooner, with more risk of flicker |
| A covered card turns grey too quickly | raise `DROP_SECONDS` (e.g. 1 s to 2 s) | it can stay out of sight longer before it is marked hidden |
| A covered card is removed while still on the table | raise `HIDDEN_SECONDS` (e.g. 5 s to 10 s) | it can stay hidden longer before it counts as picked up |
| A collected hand stays in the seats too long | lower `HIDDEN_SECONDS` (e.g. 5 s to 3 s); 0 removes at once | a hidden card counts as picked up sooner |
| The round ends while cards are only covered | raise `ROUND_END_SECONDS` (e.g. 3 s to 5 s) | the table must stay empty longer |
| The next round starts too slowly after a sweep | lower `ROUND_END_SECONDS` | the empty table is noticed sooner |
| Cards land in the wrong seat | press `1` to `5` for the right player count, then `E` to drag the zones over the real seats | the template only approximates a table |
| One card gets two numbers when nudged | raise `MATCH_DISTANCE` (e.g. 0.03 to 0.05) | a moved corner is still matched to the same card |
| Two or three decks: every card is read as two copies, both corners numbered | raise `SAME_CARD_DISTANCE` (0.12 to 0.18) above a card's diagonal in your frames; the camera is close to the table | the two corners of one card are allowed to lie farther apart |
| Two or three decks: a second copy dealt beside a card is folded into it | lower `SAME_CARD_DISTANCE` towards a card's diagonal | a copy farther away than a card's corners can be is a card of its own |
| Two boxes stack on one corner index | lower `NMS_IOU` (0.7 to 0.5) | boxes overlapping less are still merged into the most confident |
| Two or three decks: one card is still counted twice | raise `COPY_HOLD_SECONDS` (e.g. 1.5 s to 3 s) | a second read of a card must last longer beside it before it counts |
| Two or three decks: a real second copy counts too late | lower `COPY_HOLD_SECONDS` (e.g. 1.5 s to 0.5 s); 0 counts at once | a copy beside a card of its name is counted sooner |
| A turned-over hole card keeps saying BACK too long | lower `LABEL_WINDOW_SECONDS` (1.5 s to 1 s) | the name vote forgets old reads sooner |
| A card's name flips back and forth | raise `LABEL_WINDOW_SECONDS` (1.5 s to 3 s) | one bad second of reads cannot outvote the rest |
| Small or distant cards are not read | raise `INPUT_SIZE` (e.g. 1280 to 1600) | the model sees more detail; costs speed |
| The video is choppy (low fps) | lower `INPUT_SIZE` (e.g. 1280 to 960) | less work per frame |
| Cards are missed in a very dim room | `PREPROCESS = "gamma"` (try with `P` first) | the shadows are always lifted, not only below `PREPROCESS_DARK_BELOW` |
| `auto` switches on too late or too early | `PREPROCESS_DARK_BELOW` or `PREPROCESS_BRIGHT_ABOVE` | the mean grey level (0 to 255) at which it brightens or darkens |

The `*_SECONDS` settings are real time at any frame rate: the tracker times
each frame by when it was captured, and a recorded video by its position in the
file, so a replay is timed as the live run was. A time is reached on the first
frame by which that long has passed, never before, so it can run up to a frame
over: at 12.4 frames per second, the speed of the development Mac, a card needs
7 sightings (0.56 s) for `CONFIRM_SECONDS = 0.5`. Every time is at least one
frame, except `HIDDEN_SECONDS = 0` and `COPY_HOLD_SECONDS = 0`. A slower reader
has fewer, longer frames, so each one counts for more: at 6 frames per second,
3 sightings confirm a card. A sighting is kept as long as its windows look back,
however fast the camera.

## Troubleshooting

| Problem | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | another virtual environment is active | `deactivate`, then `source .venv/bin/activate` in the project folder; check `which python` |
| The page's video is black | camera permission not granted | System Settings > Privacy & Security > Camera, allow Terminal or VS Code, restart it |
| Wrong camera opens | camera numbers change when an iPhone connects or disconnects | `python read.py --list-cameras` shows a snapshot from each number |
| The phone's view is plain grey | it points at a plain surface, the lens is blocked, or it is too close to focus | aim it at the table from 50 cm or more; `--list-cameras` marks such a camera as nearly blank |
| `Could not open video source` | the camera is in use or not connected | close other apps using it (FaceTime, Zoom, Photo Booth); wake the iPhone camera |
| `no signal: press C to reconnect` | the camera stopped sending frames | reconnect the cable or wake the phone, then press `C` (see [Camera disconnects](#camera-disconnects)) |
| Bottom bar says CAPTURE MODE | no model at `MODEL_PATH` | check `models/cards/weights/best.pt` exists, or train one |
| Cards on screen but none get a number | detections too weak, or the camera is too far | see [Tuning the reader](#tuning-the-reader); move the camera closer |
| Thin grey boxes clutter the table | detections not matched to a confirmed card: cards still settling, or stray boxes | press `G` to hide them; a one-frame misread of a confirmed card's corner keeps the card's colour, not grey |
| Keys do nothing | the page does not have focus, or a text field or dropdown does | click the page outside its text fields and dropdowns |
| Training stops with an out-of-memory error | batch too large for the GPU | `BATCH_SIZE = 4` in `settings.py` |
| Training reports `device=cpu` and is very slow | wrong environment, or no GPU support | activate this project's `.venv`; on a Mac check `python -c "import torch; print(torch.backends.mps.is_available())"` |
| An export says `skip ... boxes are whole cards` | it is labelled around whole cards, not corners | relabel the corners in Roboflow and export again |
| Zones in odd places after starting | a layout saved earlier was loaded | press `E`, then right-click inside each zone to reset it, or delete `data/seats.json` |
| The video lags behind a zone drag | the detector is slow, so the reader's frames catch up late | the page's yellow preview shows the drag at once; if the lag bothers you, raise `EDIT_DETECT_EVERY` in `read.py` |
| `yolo val` results end up in `runs/detect/` | relative `project=` path | use `project="$PWD/models"` as in [Validate a model on its own](training.md#5-validate-a-model-on-its-own) |

## Known limitations

- **At most three decks.** `DECKS` and the page's `Decks` buttons allow 1 to 3.
  With more than one deck the reader tells a second copy from the same card by
  distance and by whether the first is in view. A card moved while it was covered
  or missed is the same card. A card picked up and put down far away after it was
  removed (`HIDDEN_SECONDS`) counts as another copy while copies are left. A
  second copy confirmed while the first is covered joins it and is not counted.
  Two copies dealt within half a `MATCH_DISTANCE` of each other may merge into one.
  A card bigger than `SAME_CARD_DISTANCE` is two copies until a face-down card
  has shown how big the cards are, or the setting is raised.
- **A corner misread for good** (one corner of a 2S always read as 2C) is a
  second card until the reader has measured a card's corner span, which needs
  a card to show both corners for about a second; then it joins its card. A
  card of the same rank in another suit fanned over a card whose far corner is
  covered, at about a corner span from it, would be taken for that corner.
- **Two cards of one rank fanned diagonally by about half a card** put the top
  card's near corner on the bottom card's body, where a box on the bottom
  card's pips would be; that corner joins the bottom card, and the top card is
  placed from its far corner alone. Fanned straight to the side or straight
  down they are untouched. Before the corner span is measured, a pair of one
  rank fanned along the diagonal by about two thirds of a card can merge into
  one card; once it is, the far corner lands beyond a span and they stay two.
- **Splits** must be marked by hand (`Shift+1` to `Shift+5` or the page), at most
  two hands per seat. The `--log` CSV records the seat, not the hand, so
  `evaluate.py` scores a split seat as one hand.
- **Doubles** must be marked by hand too (the `Double` toggle on the page), and
  the results chips assume a flat bet: the camera sees neither a double nor a
  bet. A busted split part the dealer collects before the dealer finishes keeps
  its bust, but it collapses the seat to one line, which records nothing more,
  so the other part stays unsettled unless it had settled first (see
  [Hand results](#seats-hands-and-the-count)).
- **Face-down cards.** All `BACK` training examples are synthetic, drawn with a
  placeholder design. Photograph your deck's back (see
  [Using your own deck](training.md#using-your-own-deck-for-synthetic-images)) before relying on it.
- **A misread that never corrects itself** stays in the count under the wrong
  name. The tracker can only follow what the model reads.
- **A face card dealt right beside a face-down card** can be taken for its reveal
  if the face-down box happens to be missed on the very frame the new card is
  confirmed. The new card then gets no number of its own: its corners join the
  face-down card, whose name is a vote between its `BACK` box and those corners,
  so it can be renamed to the new card's name and counted under it.
- **Same-colour suits** are the most common confusion (see [Results](results.md)).
  The tracker merges a corner that corrects itself and joins one that does not
  once it knows the corner span, but a card with only one corner in view that
  reads the wrong suit stays under that suit until the model reads it right.
- **A whole table out of sight for `ROUND_END_SECONDS` (3 s) ends the round.**
  Cards that come back afterwards are a new deal: counted again while copies
  are left, a duplicate otherwise. A hand over every card, a long stall, or
  skipping ahead in a video can do it.
- **No frame tiling.** A 4K frame is shrunk to `INPUT_SIZE` before detection, so
  very small indices at a large table may be lost.
- **The validation set includes synthetic images**, which makes the full score
  optimistic; report the real-photo score.
