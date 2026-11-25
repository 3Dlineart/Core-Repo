"""Tests for the subject mask, the ink cleaner and prompt routing."""

from types import SimpleNamespace

import cv2
import numpy as np

from core.local_ai.engine import includes_visible_body
from core.local_ai.ink_audit import clean_ink
from core.local_ai.prompts import build_prompt
from core.local_ai.subject import SubjectMask


def _analysis(people: int, face_height: float, height: int = 1000):
    return SimpleNamespace(
        people_count=people,
        height=height,
        face_boxes=[(0, 0, 100, face_height * height)],
    )


def test_body_instruction_only_when_the_body_is_in_frame():
    assert includes_visible_body(_analysis(1, 0.24))
    assert not includes_visible_body(_analysis(1, 0.42))
    assert not includes_visible_body(_analysis(2, 0.20))


def test_portrait_body_text_sits_before_the_closing_style_line():
    prompt = build_prompt(1, 1, True, True, "person", True)
    assert "Draw every visible part" in prompt
    assert prompt.index("Draw every visible part") < prompt.index("One thick black stroke")


def test_portrait_without_visible_body_omits_the_body_text():
    prompt = build_prompt(1, 1, True, True, "person", False)
    assert "Draw every visible part" not in prompt


def test_animal_prompt_asks_for_an_animal_not_a_human_portrait():
    prompt = build_prompt(1, 0, False, False, "animal", False)
    assert "muzzle" in prompt
    assert "The photograph contains exactly one person" not in prompt


def test_clean_ink_removes_a_component_outside_the_subject():
    image = np.full((200, 200, 3), 255, np.uint8)
    cv2.circle(image, (50, 100), 30, (0, 0, 0), -1)
    cv2.circle(image, (170, 100), 6, (0, 0, 0), -1)
    mask = np.zeros((200, 200), bool)
    mask[:, :100] = True
    subject = SubjectMask(mask=mask, source="test", coverage=0.5)

    cleaned = clean_ink(image, subject)

    assert cleaned.removed_px > 0
    assert cleaned.image[100, 50, 0] == 0
    assert cleaned.image[100, 170, 0] == 255
