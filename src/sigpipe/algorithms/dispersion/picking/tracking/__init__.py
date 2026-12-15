"""Automatic picking of dispersion curves (pick_modes), mode after mode from mode 0 up.

Mode 0 of Rayleigh waves is the slowest mode, slowing down with frequency. Its ridges are chains
of the image's peaks (chains), each the best chain left (bright and continuous: small steps,
rises held tight, short gaps), those a mode's and no other's sidelobe; mode 0 runs through the
stretches where each is the slowest ridge the image holds, from the low frequencies up, never
rising far. Each higher mode is searched above the corridor of the one below: each column scanned
up to its first local maximum reaching a fraction of the column's highest (lowest_ridge), the pick
followed past its ends as far as the ridge holds (followed_ridge), a corridor keeping the
tracking on its branch (corridor) and dynamic programming drawing the best smooth curve inside it
(track). A curve keeps only the points the data decided: above the noise floor (1/√N for N
receivers), without the artefacts no mode makes (a ridge slower than any surface wave, one rising
as a constant wavelength does, a jump onto another ridge)."""
