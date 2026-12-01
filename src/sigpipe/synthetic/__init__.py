"""Synthetic MASW lines with known answers, to test the processing algorithms against. Every draw
comes from a seeded numpy Generator, so a seed gives the same line.

Modules: grounds (the layered grounds under a line), modes (their Rayleigh waves: phase and
group velocities, the slowness along a path), shots (a shot gather over a line's ground: its
modes, body waves and air wave, and their truth).
"""
