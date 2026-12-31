# -*- coding: utf-8 -*-
"""
Identify the coordinate reference frame from a frame name or sign convention.

The Fourier time convention, exp(+/- i omega t), is tied to the assumed
direction of vertical wave propagation, so its sign determines the frame.
Magnetotellurics traditionally uses z positive down (NED).

This module must not import from ``mtpy`` to avoid circular imports.
"""

import re


_FRAME_PATTERN = re.compile(
    r"(?P<ned>ned|nez\+|z?\+|exp\(\s*\+\s*i\s*(?:w|\\omega)\s*t\))"
    r"|(?P<enu>enu|enz-|z?-|exp\(\s*-\s*i\s*(?:w|\\omega)\s*t\))"
)


def parse_coordinate_reference_frame(value: str | None) -> str:
    """
    Identify the coordinate reference frame.

    Parameters
    ----------
    value : str or None
        Case-insensitive frame name or sign convention:

        - NED: 'ned', '+', 'z+', 'nez+', 'exp(+iwt)', 'exp(+ i\\omega t)'
        - ENU: 'enu', '-', 'z-', 'enz-', 'exp(-iwt)', 'exp(- i\\omega t)'

        None is interpreted as NED.

    Returns
    -------
    str
        'NED' or 'ENU'

    Raises
    ------
    ValueError
        If value is not a recognized reference frame

    """
    if value is None:
        return "NED"

    match = _FRAME_PATTERN.fullmatch(value.strip().lower())
    if match is None:
        raise ValueError(
            f"{value} is not understood as a reference frame. Options are NED "
            "(+, z+, nez+, exp(+iwt)) or ENU (-, z-, enz-, exp(-iwt))."
        )
    return match.lastgroup.upper()
