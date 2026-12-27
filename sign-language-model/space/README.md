---
title: ASL Fingerspelling Demo
emoji: 🤟
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
pinned: false
license: mit
short_description: Recognize 6 ASL letters from the webcam (MediaPipe + k-NN)
---

# ASL fingerspelling demo (6 letters)

A learning project: the webcam frame goes to MediaPipe HandLandmarker, which finds 21 hand
points. The points are normalized (wrist at origin, scaled by palm size, left hand mirrored)
and a k-NN classifier predicts the letter. A small state machine types a letter after you
hold it for about a second.

- Letters: A, B, C, L, V, Y (static handshapes only).
- Data: about 1200 samples, one person, one camera, two recording sessions.
- Session-held-out accuracy: about 95%. Expect less on other hands, light and angles.

Reference images: Wikimedia Commons "Sign language X.svg", public domain.
