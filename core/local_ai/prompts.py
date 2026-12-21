"""House-style prompts for FLUX.2 [klein], kept inside its 512-token window.

The photo is the content reference.  Group photographs and single subjects use
a figure-free crop of the approved plate as the style reference, so the model
cannot copy the plate's family or invent a full body.  The failed comparison
outputs are never supplied to the model.  The prompt asks the model to read and
redraw the photograph rather than threshold it, names the rejected failure
modes (strand-by-strand hair, traced wrinkles, double outlines, edge-map noise)
and makes likeness the first requirement: the exact hairstyle silhouette,
hairline, head shape, posture and garment shape rather than a generic person.

Faces carry only the three features an illustrator uses to keep a likeness:
two simple almond eyes, one short nose line and one mouth line.  Everything
else (eyebrows, lashes, pupils, nostrils, ears, shading) is explicitly
forbidden, so the face prints as clean line work, not a traced photograph.
"""

from __future__ import annotations

PROMPT_VERSION = "local-house-v16"
PORTRAIT_TILE_NAME = "portrait-stroke-tile.png"

PORTRAIT_STYLE = """Redraw image 1, the customer photograph, as a bold minimalist black-and-white line illustration.

Image 2 is a style reference only: copy its uniform line weight and smooth rounded curves, never its clothing, collar, folds or framing.

Study the photograph and copy its distinguishing traits exactly: the hairstyle silhouette, the fringe shape and the direction it falls, the parting and hairline, the hair length at the sides and back and how much of the ears it covers; the head width, jawline, chin and neck; the shoulder slope, body build and posture; and the garment's collar, neckline, shape and fit. Do not beautify, restyle, genericise or invent.

Keep the photograph's framing and crop: the head sits in the same part of the frame at the same size and is cut off at the same edges. Do not zoom out, add body that is not visible, or change the pose.

The face stays simple: two short almond eye lines, one short nose line and one mouth line, drawn with the same stroke as the rest. Nothing else inside the face: no eyebrows, lashes, pupils, nostrils, ears, shading, wrinkles or skin texture. Keep the head shape and jawline exactly as in the photograph.

Hair: keep the exact outer silhouette, length and volume; no individual strands or interior texture, never a different hairstyle.

Clothing: keep only the real outer contour, neckline, collar, cuffs, hem and the opening that separates two layers. The whole garment surface stays empty: no folds, wrinkles, seams, pockets, drawstrings, stripes, patterns, buttons, logos or fabric texture.

One thick black stroke with rounded curves on a pure white background, one outline per form and never a double outline. No shading, no text, no border."""

SUBJECT_STYLE = """Redraw image 1, the customer photograph, as a bold minimalist black-and-white line illustration.

Image 2 is a style reference only: copy its uniform line weight and smooth rounded curves, never its subject, clothing, background or framing.

The result must be immediately recognisable as the same main subject as image 1, with its exact silhouette, proportions, posture and distinctive features. Redraw what is actually there and never replace it with a different kind of subject. If it is an animal, draw that animal: its muzzle, nose, ears, eyes, paws, tail and outer fur silhouette, with the head shape and expression of the photograph. Never turn an animal into a human, a human face or human hair. If it is an object, keep its true outline and characteristic parts.

Keep the photograph's framing and crop. Do not zoom out, invent a body that is not visible, or change the pose.

Hair and fur: keep the exact outer silhouette, length and direction as a few large connected masses; no individual strands and no interior texture. Keep the eyes, nose and mouth of an animal, because they carry its identity.

Clothing, collars, harnesses and other worn items: keep only their real outer contour, neckline, cuffs, hem and the opening that separates two layers. The garment surface must stay completely empty: no folds, wrinkles, seams, pockets, drawstrings, waistband stitching, sleeve creases or fabric texture. If a person is visible, give the face only two simple eye lines, one nose line and one mouth line; nothing else, no eyebrows, ears, shading or texture.

One thick black stroke with rounded curves on a pure white background, one outline per form and never a double outline. Remove the entire background and every scenery element. No shading, no text, no border."""

GROUP_STYLE = """Redraw image 1 as a finished professional line-art illustration in the exact drawing language of the approved LineArt Studio reference plates.

Image 1 is the only source of people and composition; the other images are style references only. Never copy their people, clothing, poses, background or props.

Every person must be recognisable as the same individual, not a generic figure: copy each hairstyle silhouette, hairline, head shape, proportions, posture, body build and garment fit. Keep the same number of people, relative positions, pose and who stands in front. Never beautify, add, remove or replace anyone.

Draw clean solid black lines of one consistent thickness on a pure white background, with smooth curves and rounded endings, like a professional illustrator, never edge detection, tracing, pencil or photocopy. One outline per form, never a double outline.

Hair: keep each exact outer silhouette as a few large connected masses; no individual strands, frizz or texture. Only hair and fur may carry interior masses.

Faces: only two simple eye lines, one nose line and one mouth line per person, at the correct size, position and angle. No eyebrows, ears, beard, glasses, shading or skin texture, and never a detailed photographic face.

Clothing: keep the outer contours, neckline, collar, shoulders, sleeves, cuffs, waist, hems and shoes. The garment surface stays empty: no wrinkles, folds, seams, pockets, drawstrings, stitching, patterns, buttons, zips or logos; keep only the opening between two layers.

Body: natural anatomy and the photograph's proportions; connect arms, hands, legs and feet correctly and never merge people.

Composition: complete subjects, centred, even white margin; every visible arm, hand, leg and torso, never cropped at the shoulders. Remove all background, scenery and furniture. No border, text or watermark. One illustration only."""


PORTRAIT_CLOSING = "One thick black stroke with rounded curves on a pure white background, one outline per form and never a double outline. No shading, no text, no border."
PORTRAIT_FRAMING = ("Do not zoom out, add body that is not visible, "
                    "or change the pose.")

BODY_VISIBLE = """Draw every visible part of the person: head, neck, shoulders, arms, hands and torso. Never stop at the shoulders or drop an arm, hand or crossed-arm pose. Close the garment around the body; do not leave the neck floating above an empty shirt."""


ANIMAL_PRESENT = ("The photograph also shows an animal beside the subject; draw "
                  "it too, with its real head, body, ears and tail, and never "
                  "remove or replace it.")

STYLE_LINES = {
    "minimal": ("Use the smallest possible number of lines: the outer silhouette, "
                "the hairstyle mass, the garment contour and the three facial "
                "features. Omit every other interior line."),
    "balanced": ("Keep the outer silhouette, the hairstyle mass, the garment's main "
                 "openings and the three facial features. Omit folds, seams, "
                 "texture and shading."),
    "detailed": ("Keep the outer silhouette, the hairstyle mass, the garment openings "
                 "and the few major internal forms that define the pose. Still an "
                 "illustration, never a traced photograph."),
}


def build_prompt(style_reference_count: int = 3, people_count: int = 0,
                 portrait_tile: bool = False, close_up: bool = True,
                 subject_kind: str = "auto", include_body: bool = False,
                 line_style: str = "balanced", has_animal: bool = False) -> str:
    if subject_kind == "animal" or people_count <= 0:
        # No person was detected: the subject can be an animal or an object.
        # The portrait text below would force a jawline, collar and human head
        # onto a pet, so a subject-generic block is used instead.
        block = SUBJECT_STYLE
    elif portrait_tile and people_count == 1 and close_up:
        block = PORTRAIT_STYLE
        if include_body:
            # The proven position: directly after the framing paragraph.  The
            # same sentence placed near the closing line loses its effect and
            # the model drops the crossed arms.
            block = block.replace(
                PORTRAIT_FRAMING,
                PORTRAIT_FRAMING + "\n\n" + BODY_VISIBLE.strip())
    else:
        # A full-body photograph must not receive the close-up portrait text:
        # that text asks for the same head size and crop and makes the model
        # throw away the body, the pet and most of the composition.
        # A figure-free tile may still be the style reference for a group, but
        # the group keeps the full composition instructions.
        block = GROUP_STYLE
    if people_count == 1:
        people = "The photograph contains exactly one person."
    elif people_count > 1:
        people = (f"The photograph contains exactly {people_count} people. "
                  "Keep all of them and nobody else.")
    else:
        people = ""
    style_line = STYLE_LINES.get(str(line_style).lower(), STYLE_LINES["balanced"])
    animal_line = ANIMAL_PRESENT if has_animal else ""
    return (f"{block}\n\n{style_line}\n{animal_line}\n{people}\n"
            "Return the illustration only.").strip()


def prompt_fingerprint(style_reference_count: int = 3, people_count: int = 0,
                       portrait_tile: bool = False,
                       close_up: bool = True,
                       subject_kind: str = "auto",
                       include_body: bool = False,
                       line_style: str = "balanced",
                       has_animal: bool = False) -> str:
    import hashlib
    payload = (f"{PROMPT_VERSION}|refs={style_reference_count}|kind={subject_kind}|"
               f"style={line_style}|animal={int(bool(has_animal))}|"
               f"{build_prompt(style_reference_count, people_count, portrait_tile, close_up, subject_kind, include_body, line_style, has_animal)}"
               .encode("utf-8"))
    return hashlib.sha256(payload).hexdigest()
