"""Holosoma-Tracker's cascaded retargeter (arXiv 2611.40248, Appendix E) on the T2.

Adapted from holosoma_retargeting's ``cascaded_retargeting`` (github.com/amazon-far/holosoma,
release/holosoma-tracker, Apache-2.0): calibrated source targets, GMR (mink IK with self- and
ground-collision avoidance), One-Euro smoothing, spike repair and a contact-aware root lift.
The robot tables are our T2 SoMA registration (``robots/t2/retarget/soma``); admission is
``retarget/qc.py``.
"""
