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
short_description: Recognize 24 static ASL letters from the webcam (MediaPipe)
---

# ASL fingerspelling demo (24 static letters)

A learning project: the webcam frame goes to MediaPipe HandLandmarker, which finds 21 hand
points. The points are normalized (wrist at origin, scaled by palm size, left hand mirrored)
and turned into 101 features: the 63 coordinates plus joint angles, fingertip distances,
thumb position and hand orientation. A logistic regression predicts one of 24 static letters
or NONE ("not a letter"). A small state machine types a letter after you hold it for about a second.

- Letters: all static ASL letters (J and Z need motion and are not in this demo).
- Data: about 3700 samples, one person, one camera. A, B, C, L, V, Y come from three
  recording sessions, the other letters from one.
- Session-held-out accuracy on the three-session letters: about 99%. Expect less on other hands,
  light and angles. NONE is the weakest class.

Reference images: Wikimedia Commons "Sign language X.svg", public domain.
