# SOMA evaluation runtime scripts

`P0x/cut_soma_segments.py` cuts the SOMA anatomy, aligned to participant P0x, into body segments with that participant's SIPP planes.

The inputs, `P0x/p0x_skel_neutral.npz` and `P0x/aligned/{skin,muscle,skeleton}_{lower,trunk}.obj`, are derived from study participants' body shapes and from the SOMA S1 assets. They are not part of the repository. Regenerate them from the MRIgait study data (`MRIGAIT_HOST_DIR`) and the SOMA S1 assets (`SOMA_S1_HOST_DIR`) where you have access to both.
