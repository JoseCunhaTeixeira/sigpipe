"""Automatic picking of dispersion curves (pick_modes), mode after mode from mode 0 up.

Mode 0 of Rayleigh waves is the slowest: its ridge is the lowest of an image, the higher modes'
above it. Each column is scanned up from the shortest wavelength searched (a receiver spacing by
default) to its first local maximum reaching a fraction of the column's highest (lowest_ridge);
the pick then follows its ridge past its ends as far as the ridge holds (followed_ridge), so
that a dimmer sidelobe or alias under a fading ridge does not end it. A corridor around the
ridge keeps the tracking on its branch (corridor), and dynamic programming draws the best
smooth curve inside it (track). A curve keeps only the points the data decided: its longest continuous run above the
noise floor (1/√N for N receivers), without the artefacts no mode makes (a ridge slower than any
surface wave, one rising as a constant wavelength does, a jump onto another ridge). Each higher
mode is then searched above the corridor of the one below, the same way."""
