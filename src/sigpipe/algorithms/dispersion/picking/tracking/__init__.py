"""Automatic picking of dispersion curves: malw-pipe's picker, adapted to Rayleigh waves. The
fundamental mode is the lowest ridge above the
aliasing floor; a corridor keeps the tracking on its branch, and dynamic programming draws the
best smooth curve inside it. Each higher mode is searched above the one below; each curve keeps
only the points the data decided."""
