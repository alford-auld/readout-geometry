"""Experiment stages of milestone M1 of the readout-geometry study (spec v0.2, sections 5 E1/E2, 9).

Stages (run through ``python -m readout_geometry.run_m1``):

``extract``      position sets and cached last-layer hidden states (:mod:`.extract`)
``e1``           per-position Fisher spectra and the permuted-codebook contrast, H2 (:mod:`.e1_spectrum`)
``e2``           contextual visibility ratio per token type, H3 (:mod:`.e2_context`)
``wic``          WiC pair features and classifiers, H4 / H4b (:mod:`.e2_wic`)
``report``       markdown report from the JSON summaries (:mod:`.report`)

Shared configuration, logging, seeding, bootstrap helpers and the frequency-matched codebook
permutation live in :mod:`.common`.
"""
