"""Synthetic MASW lines with known answers, to test the processing algorithms against. Every draw
comes from a seeded numpy Generator, so a seed gives the same line.

Modules: grounds (the layered grounds under a line), modes (their Rayleigh waves: phase and
group velocities, the slowness along a path), shots (a shot gather over a line's ground: its
modes, body waves and air wave, and their truth), noise (the noise and the bad traces added to
a record: white and band-limited noise, bursts, dead, clipped, reversed and ringing traces),
passive (noise sources whose waves travel through the ground: a distant noise field, and a
passing vehicle), lines (a whole line made from a LineSpec: its geometry, its records with their
noise and bad traces, its truth, written as a profile PAC reads), library (the fixed, seeded set of
260 LineSpecs every step is scored on, and 12 of them light enough for fast tests), scoring (the
scores a step is judged by against a line's truth: the mute, M0, the window length, the image's
band and grid, and the inversion's Vs).
"""
