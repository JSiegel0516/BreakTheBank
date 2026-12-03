# ruff: noqa: N999  (the cardReader folder name is camelCase by project convention)
"""The browser page read.py serves: the reader's only screen.

    snapshot.py -> the reader's state for one frame as a plain dict, and the page's buttons
    server.py   -> serves page.html, streams snapshots to it as Server-Sent Events and the
                   video as MJPEG, and queues the buttons, keys, and drags sent from it
    page.html   -> the page: video, count, Cards Left grid, hands with hints, key buttons, status
"""
