"""The instance renderer draws separate subjects, not one union blob."""

from __future__ import annotations

import numpy as np

from core.local_ai.instances import Instance, InstanceSet, compose_instances
from core.settings import LineParams


def test_two_instances_produce_two_unconnected_outlines():
    photo = np.full((400, 600, 3), 255, np.uint8)
    left = np.zeros((400, 600), bool)
    right = np.zeros((400, 600), bool)
    left[120:330, 60:220] = True
    right[120:330, 320:520] = True

    found = InstanceSet([Instance(left, kind="person", score=0.9),
                         Instance(right, kind="animal", score=0.9)],
                        source="test")
    art = compose_instances(photo, [], found, LineParams(line_style="minimal"))

    assert art.ink.shape == (400, 600)
    assert art.ink.max() == 255
    assert art.outlines >= 2
    # The gap between the two masks must stay empty: no bridged blob.
    assert int(art.ink[200:260, 260:300].max()) == 0
    # Both subjects are drawn.
    assert int(art.ink[120:330, 60:220].max()) == 255
    assert int(art.ink[120:330, 320:520].max()) == 255


def test_empty_instance_set_is_an_empty_drawing():
    photo = np.full((120, 120, 3), 255, np.uint8)
    art = compose_instances(photo, [], InstanceSet(), LineParams())
    assert art.outlines == 0
    assert int(art.ink.max()) == 0
