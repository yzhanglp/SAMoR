"""Caption and motion eligibility rules for 64-frame training windows.

text_ok accepts single-phase captions; starts_ok_of checks motion coverage;
gait_text_ok selects single cyclic gaits.
"""
import re

import numpy as np

SEQ = re.compile(r"\b(then|after|afterwards?|before|followed|finally|first|until|again|begins?|starts?|ends?|stops?|later|next|once|twice|few|"
                 r"briefly|while|as|into|onto|back|returns?|repeats?)\b|,|;")
BODY = r"(?:its |his |her |both |the )?(?:arms?|legs?|hands?|feet|foot|head|tail|wings?|torso|hips?|shoulders?|body|neck|fists?|paws?|claws?|jaws?|ears?|knees?|elbows?|chest|back|antennae|tentacles?|fins?)"
AND_OK = re.compile(r" and " + BODY + r"\b")
TRANS = re.compile(r"\b(falls?|falling|lands?|landing|jumps?|jumping|leaps?|leaping|sits?|sitting|stands? up|gets? up|lies? down|lays? down|"
                   r"rises?|rising|turns?|turning|picks?|throws?|kicks?|kicking|punch\w*|strikes?|attacks?|attacking|bites?|biting|hits?|dies|"
                   r"dying|collaps\w*|roars?|roaring|dodges?|grabs?|catch\w*|push\w*|pulls?|lifts?|raises?|lowers?|bows?|reach\w*|crouch\w*|"
                   r"kneel\w*|squat\w*|shoots?|swings?|spins?|rolls?|flips?|fires?|casts?|slash\w*|stabs?|blocks?|taunts?|celebrat\w*|salut\w*|"
                   r"points?|stretch\w*|steps?|stepping|stumbl\w*|trips?|recoil\w*|react\w*|gets? hit|lunges?|pounces?|charges?|dashes?|"
                   r"takes? off|lifts? off|dives?|diving|emerges?|appears?|wakes?|sleeps? |lies|lying|transforms?|opens?|closes?|"
                   r"draws?|sheath\w*|reloads?|aims?|clap\w*|cheer\w*|wav\w*|nods?|shakes? (?:its|his|her)? ?head|looks? (?:up|down|back|left|right)|"
                   r"\w*flip\w*|somersault\w*|cartwheel\w*|performs?|gestur\w*|thrusts?|jerks?|bends?|bending|doubles? over)\b")


def text_ok(t):
    t = ' ' + t.lower().strip().rstrip('.') + ' '
    if SEQ.search(t) or TRANS.search(t):
        return False
    rest = AND_OK.sub(' ', t)                                         # "its hips and arms": noun conjunction (simultaneous body parts)
    return ' and ' not in rest


def starts_ok_of(z, F):
    P = z['positions'].astype(np.float64); root = z['root_translation_pos'].astype(np.float64); rel = P - P[:, :1]; Sz = 0.94 * 2
    js = np.linalg.norm(np.diff(rel, axis=0), axis=-1).mean(1) * 30 / Sz; rs = np.linalg.norm(np.diff(root[:, :2], axis=0), axis=-1) * 30 / Sz; jm, rm = js.mean(), rs.mean()
    N = (F + 3) // 4; ok = np.zeros(max(N - 16 + 1, 0), bool)
    for st in range(0, N - 16 + 1):
        a, b = 4 * st, min(4 * st + 64, F) - 1
        if b - a < 32: continue
        cj, cr = js[a:b].mean(), rs[a:b].mean(); ok[st] = (0.6 * jm <= cj <= 1.6 * jm) and ((cr < 0.25) if rm < 0.15 else (0.6 * rm <= cr <= 1.6 * rm))
    return ok


GAIT = re.compile(r'\b(walk|walks|walking|trot|trots|trotting|run|runs|running|gallop|gallops|galloping|jog|jogs|jogging|canter|canters|lope|lopes|prowl|prowls|stalk|stalks|sneak|sneaks|pace|paces|strides?)\b', re.I)
STAGE = re.compile(r'\b(then|before|after|until|stops?|stopping|starts?|starting|begins?|beginning|turns?|turning|jumps?|jumping|leaps?|leaping|lands?|landing|rises?|rising|sits?|sitting|lies|lying|lays?|falls?|attacks?|bites?|spins?|rolls?|eats?|drinks?|dies|kneels?|rears?|pounces?|lunges?|slows|speeds|accelerat\w*|transition\w*)\b', re.I)


def gait_text_ok(t):
    return bool(GAIT.search(t)) and not STAGE.search(t)
