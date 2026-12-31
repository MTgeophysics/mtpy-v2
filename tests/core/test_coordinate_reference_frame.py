# -*- coding: utf-8 -*-
"""Tests for identifying the coordinate reference frame."""

import pytest
from mt_metadata.common.enumerations import SignConventionEnum

from mtpy.core.coordinate_reference_frame import parse_coordinate_reference_frame


@pytest.mark.parametrize(
    "value, expected",
    [
        (None, "NED"),
        ("+", "NED"),
        ("z+", "NED"),
        ("nez+", "NED"),
        (" NED ", "NED"),
        ("exp(+iwt)", "NED"),
        ("exp(+ i\\omega t)", "NED"),
        ("exp(+i\\omega t)", "NED"),
        ("-", "ENU"),
        ("z-", "ENU"),
        ("enz-", "ENU"),
        ("ENU", "ENU"),
        ("exp(-iwt)", "ENU"),
        ("exp(- i\\omega t)", "ENU"),
        ("exp(-i\\omega t)", "ENU"),
    ],
)
def test_parse_coordinate_reference_frame(value, expected):
    assert parse_coordinate_reference_frame(value) == expected


@pytest.mark.parametrize("sign", list(SignConventionEnum))
def test_parses_all_metadata_sign_conventions(sign):
    assert parse_coordinate_reference_frame(sign) in {"NED", "ENU"}


@pytest.mark.parametrize("value", ["", "ne", "+-", "exp(iwt)", "bad_frame"])
def test_parse_coordinate_reference_frame_invalid_raises(value):
    with pytest.raises(ValueError, match="is not understood as a reference frame"):
        parse_coordinate_reference_frame(value)
