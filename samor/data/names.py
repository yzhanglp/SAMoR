"""
data/process/name_utils.py — Unified joint name cleaning and canonicalization.

Two-level API:
  clean_joint_name()       — surface cleaning for CLIP text encoding
  canonicalize_joint_name() — maps to a fixed codebook of canonical body-part names
"""

import re

# ── Stage 1: Surface cleaning ─────────────────────────────────────

# Common prefixes to strip (case-insensitive matching)
_STRIP_PREFIXES = [
    'mixamorig', 'Armature',
    'Bip001', 'Bip01', 'Bip02', 'Bip',  # Bip001 before Bip01
    'BN', 'NPC', 'Bone', 'DEF', 'ORG', 'MCH', 'ctrl', 'Rig',
    'Character1', 'Character', 'char', 'hero',
    'Skeleton', 'Skel', 'SK', 'jnt', 'joint',
    'Elk', 'Sabrecat', 'Fox', 'NPC',
    'jt', 'Arm', 'Bn',
]

# Build regex: match prefix followed by separator (_, :, |, .) at start
_PREFIX_RE = re.compile(
    r'^(?:' + '|'.join(re.escape(p) for p in _STRIP_PREFIXES) + r')[\s_:.|]+',
    re.IGNORECASE
)


def clean_joint_name(name: str) -> str:
    """
    Clean a raw joint name for CLIP text encoding.

    Steps:
      1. Strip namespace separators: 'Idle:mixamorig:Hips' → 'Hips'
      2. Strip pipe separators: 'Armature|Hips' → 'Hips'
      3. Strip common prefixes: 'Bip01_Pelvis' → 'Pelvis'
      4. Suffix/prefix L/R → Left/Right (multiple patterns)
      5. Replace underscores/dots with spaces
      6. Split CamelCase: 'LeftForeArm' → 'Left Fore Arm'
      7. Collapse whitespace
    """
    if not name:
        return ''
    name = str(name)

    # 1. Strip everything before last ':'
    if ':' in name:
        name = name.rsplit(':', 1)[-1]

    # 2. Strip everything before last '|'
    if '|' in name:
        name = name.rsplit('|', 1)[-1]

    # 3. Strip common prefixes (Bip01_, Bip001_, NPC_, BN_, mixamorig_, etc.)
    # Apply repeatedly in case of nested prefixes
    for _ in range(3):
        new = _PREFIX_RE.sub('', name)
        if new == name:
            break
        name = new

    # 4. Handle L/R → Left/Right
    # Suffix patterns: _L, .L, _R, .R, ' L', ' R' at end of string
    stripped = re.sub(r'[\s_.]L$', '', name).strip()
    if stripped != name:
        name = 'Left ' + stripped
    else:
        stripped = re.sub(r'[\s_.]R$', '', name).strip()
        if stripped != name:
            name = 'Right ' + stripped

    # Prefix patterns: L_, L , R_, R  at start (after prefix strip)
    if re.match(r'^L[_\s]', name):
        name = 'Left ' + name[2:]
    elif re.match(r'^R[_\s]', name):
        name = 'Right ' + name[2:]

    # 5. Replace underscores and dots with spaces
    name = name.replace('_', ' ').replace('.', ' ')

    # 6. Split CamelCase: 'LeftForeArm' → 'Left Fore Arm'
    name = re.sub(r'([a-z])([A-Z])', r'\1 \2', name)

    # 7. Collapse multiple spaces
    name = re.sub(r'\s+', ' ', name).strip()

    return name


# ── Stage 2: Canonical mapping ────────────────────────────────────

# Synonym groups: first entry = canonical name.
# All matching is done in lowercase after clean_joint_name().
_SYNONYM_GROUPS = [
    # ── Root / Torso ──
    ['hips', 'pelvis', 'root', 'hip', 'root joint',
     'left pelvis', 'right pelvis', 'center of mass',
     'koshi', 'pelvis0'],  # koshi = 腰 (Japanese Truebones)
    ['spine', 'hara', 'senaka'],  # hara = 腹, senaka = 背中
    ['spine1', 'spine 1', 'spine 01'],
    ['spine2', 'spine 2', 'spine 02'],
    ['spine3', 'spine 3', 'spine 03'],
    ['chest', 'upper chest', 'torso', 'mune'],  # mune = 胸 (Japanese)
    ['body'],

    # ── Neck / Head ──
    ['neck', 'kubi'],  # kubi = 首 (Japanese)
    ['neck1', 'neck 1', 'neck 01'],
    ['neck2', 'neck 2', 'neck 02'],
    ['head', 'head nub', 'head end', 'head armature', 'atama'],  # atama = 頭

    # ── Left arm chain ──
    ['left clavicle', 'left collar', 'clavicle l'],
    ['left shoulder', 'left kata'],   # kata = 肩
    ['left upper arm', 'left arm', 'upperarm l', 'left upperarm'],
    ['left elbow', 'left hiji'],      # hiji = 肘
    ['left forearm', 'left fore arm', 'left lower arm',
     'l forearm', 'lowerarm l', 'left lowerarm'],
    ['left wrist'],
    ['left hand', 'hand l', 'left te'],  # te = 手

    # ── Right arm chain ──
    ['right clavicle', 'right collar', 'clavicle r'],
    ['right shoulder', 'right kata'],
    ['right upper arm', 'right arm', 'upperarm r', 'right upperarm'],
    ['right elbow', 'right hiji'],
    ['right forearm', 'right fore arm', 'right lower arm',
     'r forearm', 'lowerarm r', 'right lowerarm'],
    ['right wrist'],
    ['right hand', 'hand r', 'right te'],

    # ── Left leg chain ──
    ['left upper leg', 'left up leg', 'left thigh',
     'l thigh', 'thigh l', 'left hip', 'left momo'],  # momo = 腿
    ['left knee', 'left hiza'],                         # hiza = 膝
    ['left leg', 'left lower leg', 'left calf', 'left shin',
     'l calf', 'calf l'],
    ['left horse link'],
    ['left ankle'],
    ['left foot', 'l foot', 'foot l', 'ball l', 'left ball', 'left ashi'],  # ashi = 足
    ['left toe', 'left toe base', 'left toe0', 'l toe0',
     'left toe 0', 'left toe0nub'],
    ['left toe end', 'left toe nub'],
    ['left heel', 'heel l'],

    # ── Right leg chain ──
    ['right upper leg', 'right up leg', 'right thigh',
     'r thigh', 'thigh r', 'right hip', 'right momo'],
    ['right knee', 'right hiza'],
    ['right leg', 'right lower leg', 'right calf', 'right shin',
     'r calf', 'calf r'],
    ['right horse link'],
    ['right ankle'],
    ['right foot', 'r foot', 'foot r', 'ball r', 'right ball', 'right ashi'],
    ['right toe', 'right toe base', 'right toe0', 'r toe0',
     'right toe 0', 'right toe0nub'],
    ['right toe end', 'right toe nub'],
    ['right heel', 'heel r'],

    # ── Tail ──
    ['tail', 'sippo', 'shippo'],  # sippo/shippo = 尻尾 (Japanese)
    ['tail1', 'tail 1', 'tail 01', 'sippo01', 'sippo 01'],
    ['tail2', 'tail 2', 'tail 02', 'sippo02', 'sippo 02'],
    ['tail3', 'tail 3', 'tail 03', 'sippo03', 'sippo 03'],
    ['tail4', 'tail 4', 'tail 04', 'sippo04', 'sippo 04'],
    ['tail5', 'tail 5', 'tail 05', 'sippo05', 'sippo 05'],

    # ── Wing ──
    ['left wing1', 'wing l 01', 'left wing 01', 'left wing 1'],
    ['left wing2', 'wing l 02', 'left wing 02', 'left wing 2'],
    ['left wing3', 'wing l 03', 'left wing 03', 'left wing 3'],
    ['left wing4', 'wing l 04', 'left wing 04', 'left wing 4'],
    ['right wing1', 'wing r 01', 'right wing 01', 'right wing 1'],
    ['right wing2', 'wing r 02', 'right wing 02', 'right wing 2'],
    ['right wing3', 'wing r 03', 'right wing 03', 'right wing 3'],
    ['right wing4', 'wing r 04', 'right wing 04', 'right wing 4'],

    # ── Face (minimal) ──
    ['jaw', 'mouth', 'mouth 01', 'mouth l 01', 'mouth r 01', 'ago'],  # ago = 顎
    ['left eye', 'eye l 01', 'eye l'],
    ['right eye', 'eye r 01', 'eye r'],
    ['left ear', 'ear l', 'ear l 01'],
    ['right ear', 'ear r', 'ear r 01'],
    ['tongue', 'tongue 01', 'thouge 01'],
    ['tongue2', 'tongue 02', 'thouge 02'],
    ['nose', 'nose 01'],
    ['left eyebrow'],
    ['right eyebrow'],

    # ── Fingers (simplified — map all finger variants to per-finger canonical) ──
    ['left finger0', 'left hand thumb1', 'left finger0nub',
     'left hand thumb2', 'left hand thumb3',
     'thumb 01 l', 'thumb 02 l', 'thumb l'],
    ['right finger0', 'right hand thumb1', 'right finger0nub',
     'right hand thumb2', 'right hand thumb3',
     'thumb 01 r', 'thumb 02 r', 'thumb r'],
    ['left finger1', 'left hand index1', 'left finger01',
     'left hand index2', 'left hand index3', 'left finger1nub',
     'left finger11', 'index 01 l', 'index 02 l', 'index l'],
    ['right finger1', 'right hand index1', 'right finger01',
     'right hand index2', 'right hand index3', 'right finger1nub',
     'right finger11', 'index 01 r', 'index 02 r', 'index r'],
    ['left finger2', 'left hand middle1', 'left hand middle2', 'left hand middle3'],
    ['right finger2', 'right hand middle1', 'right hand middle2', 'right hand middle3'],
    ['left finger3', 'left hand ring1', 'left hand ring2', 'left hand ring3'],
    ['right finger3', 'right hand ring1', 'right hand ring2', 'right hand ring3'],
    ['left finger4', 'left hand pinky1', 'left hand pinky2', 'left hand pinky3'],
    ['right finger4', 'right hand pinky1', 'right hand pinky2', 'right hand pinky3'],

    # ── Multi-leg segments (insects/spiders) ──
    ['left leg1', 'leg l 01'],
    ['left leg2', 'leg l 02'],
    ['left leg3', 'leg l 03'],
    ['left leg4', 'leg l 04'],
    ['right leg1', 'leg r 01'],
    ['right leg2', 'leg r 02'],
    ['right leg3', 'leg r 03'],
    ['right leg4', 'leg r 04'],
]

# Build fast lookup: lowered synonym → canonical name
_CANONICAL_MAP = {}
_CANONICAL_SET = set()
for _group in _SYNONYM_GROUPS:
    _canonical = _group[0]
    _CANONICAL_SET.add(_canonical)
    for _syn in _group:
        _CANONICAL_MAP[_syn] = _canonical

# Full codebook list (ordered)
CODEBOOK = ['[UNK]'] + [g[0] for g in _SYNONYM_GROUPS]
CODEBOOK_TO_IDX = {name: i for i, name in enumerate(CODEBOOK)}


def canonicalize_joint_name(raw_name: str):
    """
    raw name → (canonical_name, codebook_index).

    Returns ('[UNK]', 0) if no canonical mapping found.
    """
    cleaned = clean_joint_name(raw_name)
    if not cleaned:
        return '[UNK]', 0

    low = cleaned.lower().strip()

    # Skip pure numbers or 'bone'
    if re.match(r'^\d+$', low) or low == 'bone':
        return '[UNK]', 0

    # Direct lookup
    if low in _CANONICAL_MAP:
        canon = _CANONICAL_MAP[low]
        return canon, CODEBOOK_TO_IDX[canon]

    # Strip residual bip-style prefix
    stripped = re.sub(r'^bip\d*\s+', '', low)
    if stripped != low and stripped in _CANONICAL_MAP:
        canon = _CANONICAL_MAP[stripped]
        return canon, CODEBOOK_TO_IDX[canon]

    # Strip leading 'rig ' prefix
    if low.startswith('rig '):
        stripped = low[4:]
        if stripped in _CANONICAL_MAP:
            canon = _CANONICAL_MAP[stripped]
            return canon, CODEBOOK_TO_IDX[canon]

    # Remove trailing numbers: 'spine 04' → 'spine'
    no_num = re.sub(r'\s*\d+$', '', low).strip()
    if no_num and no_num in _CANONICAL_MAP:
        canon = _CANONICAL_MAP[no_num]
        return canon, CODEBOOK_TO_IDX[canon]

    # After number strip, re-check L/R suffix: 'collar l 04' → 'collar l' → 'left collar'
    if no_num and no_num != low:
        if no_num.endswith(' l') or no_num.endswith(' r'):
            side = 'left' if no_num.endswith(' l') else 'right'
            base = no_num[:-2].strip()
            sided = side + ' ' + base
            if sided in _CANONICAL_MAP:
                canon = _CANONICAL_MAP[sided]
                return canon, CODEBOOK_TO_IDX[canon]
            # Also try 'upper arm' → 'left upper arm'
            if base in _CANONICAL_MAP:
                canon = _CANONICAL_MAP[base]
                sided_canon = side + ' ' + canon
                if sided_canon in _CANONICAL_MAP:
                    canon = _CANONICAL_MAP[sided_canon]
                    return canon, CODEBOOK_TO_IDX[canon]

    # Try removing two layers of trailing numbers:
    # 'left hand index3 014' → 'left hand index3' → 'left hand index3'
    no_num2 = re.sub(r'\s*\d+$', '', no_num).strip()
    if no_num2 and no_num2 != no_num and no_num2 in _CANONICAL_MAP:
        canon = _CANONICAL_MAP[no_num2]
        return canon, CODEBOOK_TO_IDX[canon]

    # Try 'root joint' → 'root' → hips
    first_word = low.split()[0] if low.split() else ''
    if first_word in _CANONICAL_MAP:
        canon = _CANONICAL_MAP[first_word]
        return canon, CODEBOOK_TO_IDX[canon]

    # Try dropping first word as unknown prefix: "character1 left leg" → "left leg"
    words = low.split()
    if len(words) >= 2:
        tail = ' '.join(words[1:])
        if tail in _CANONICAL_MAP:
            canon = _CANONICAL_MAP[tail]
            return canon, CODEBOOK_TO_IDX[canon]
        # Also try with trailing numbers stripped
        tail_no_num = re.sub(r'\s*\d+$', '', tail).strip()
        if tail_no_num and tail_no_num in _CANONICAL_MAP:
            canon = _CANONICAL_MAP[tail_no_num]
            return canon, CODEBOOK_TO_IDX[canon]

    # ── Keyword-based fallback for part assignment ──
    # Catches patterns like "hero wing right 02", "ArmRCollarbone", etc.
    _KW_MAP = [
        # (keywords_any, keywords_side, canonical)
        (['wing'], 'left',  'left wing1'),
        (['wing'], 'right', 'right wing1'),
        (['thigh', 'femur', 'upleg', 'up leg'], 'left',  'left upper leg'),
        (['thigh', 'femur', 'upleg', 'up leg'], 'right', 'right upper leg'),
        (['calf', 'tibia', 'shin', 'lowleg', 'lower leg'], 'left',  'left leg'),
        (['calf', 'tibia', 'shin', 'lowleg', 'lower leg'], 'right', 'right leg'),
        (['hoof', 'paw', 'cannon', 'phalanx'], 'left',  'left foot'),
        (['hoof', 'paw', 'cannon', 'phalanx'], 'right', 'right foot'),
        (['claw', 'toe'], 'left',  'left toe'),
        (['claw', 'toe'], 'right', 'right toe'),
        (['muzzle', 'jaw', 'mouth'], None, 'jaw'),
        (['tongue', 'tunge'], None, 'tongue'),
        (['eye'], 'left',  'left eye'),
        (['eye'], 'right', 'right eye'),
        (['ear'], 'left',  'left ear'),
        (['ear'], 'right', 'right ear'),
        (['tail', 'sippo'], None, 'tail'),
        (['neck', 'kubi'], None, 'neck'),
    ]
    for kws, side, canon in _KW_MAP:
        if any(kw in low for kw in kws):
            if side is None or side[0] in low:  # 'l' in low for left, 'r' for right
                # More precise side check
                is_left = any(x in low for x in ['left', '_l_', '_l ', ' l ', ' l_', 'l_0', 'left'])
                is_right = any(x in low for x in ['right', '_r_', '_r ', ' r ', ' r_', 'r_0', 'right'])
                if side == 'left' and not is_left:
                    continue
                if side == 'right' and not is_right:
                    continue
                if side is None or (side == 'left' and is_left) or (side == 'right' and is_right):
                    return canon, CODEBOOK_TO_IDX.get(canon, 0)

    return '[UNK]', 0


# ── 8-Part body region mapping (canonical name → part index) ────────
# Used by attention supervision loss. K=8 semantic parts:
#   0: lower_torso   1: upper_torso   2: head_neck
#   3: left_arm      4: right_arm     5: left_leg
#   6: right_leg     7: tail
# Returns -1 for canonical names not assigned to any part (unknown joints)
_CANON_TO_PART_8 = {
    # 0: lower_torso
    'hips': 0, 'body': 0,
    # 1: upper_torso
    'spine': 1, 'spine1': 1, 'spine2': 1, 'spine3': 1, 'chest': 1,
    # 2: head_neck
    'neck': 2, 'neck1': 2, 'neck2': 2, 'head': 2,
    'jaw': 2, 'left eye': 2, 'right eye': 2, 'nose': 2,
    'left ear': 2, 'right ear': 2, 'tongue': 2, 'tongue2': 2,
    'left eyebrow': 2, 'right eyebrow': 2,
    # 3: left_arm (includes left wing)
    'left clavicle': 3, 'left shoulder': 3, 'left upper arm': 3,
    'left elbow': 3, 'left forearm': 3, 'left wrist': 3, 'left hand': 3,
    'left finger0': 3, 'left finger1': 3, 'left finger2': 3,
    'left finger3': 3, 'left finger4': 3,
    'left wing1': 3, 'left wing2': 3, 'left wing3': 3, 'left wing4': 3,
    # 4: right_arm (includes right wing)
    'right clavicle': 4, 'right shoulder': 4, 'right upper arm': 4,
    'right elbow': 4, 'right forearm': 4, 'right wrist': 4, 'right hand': 4,
    'right finger0': 4, 'right finger1': 4, 'right finger2': 4,
    'right finger3': 4, 'right finger4': 4,
    'right wing1': 4, 'right wing2': 4, 'right wing3': 4, 'right wing4': 4,
    # 5: left_leg
    'left upper leg': 5, 'left knee': 5, 'left leg': 5,
    'left horse link': 5, 'left ankle': 5, 'left foot': 5,
    'left toe': 5, 'left toe end': 5, 'left heel': 5,
    'left leg1': 5, 'left leg2': 5, 'left leg3': 5, 'left leg4': 5,
    # 6: right_leg
    'right upper leg': 6, 'right knee': 6, 'right leg': 6,
    'right horse link': 6, 'right ankle': 6, 'right foot': 6,
    'right toe': 6, 'right toe end': 6, 'right heel': 6,
    'right leg1': 6, 'right leg2': 6, 'right leg3': 6, 'right leg4': 6,
    # 7: tail
    'tail': 7, 'tail1': 7, 'tail2': 7, 'tail3': 7, 'tail4': 7, 'tail5': 7,
}

PART_8_NAMES = ['lower_torso', 'upper_torso', 'head_neck',
                'left_arm', 'right_arm', 'left_leg', 'right_leg', 'tail']


def canonical_to_part8(canon_name: str) -> int:
    """Map canonical joint name to 8-part index. Returns -1 if unassigned."""
    return _CANON_TO_PART_8.get(canon_name, -1)


# K=12: split the 4 end-effectors off arms/legs into dedicated groups (EE-token variant).
#   arm keeps clavicle/shoulder/upper/elbow/forearm(+wing); HAND = wrist/hand/fingers.
#   leg keeps upper-leg/knee/leg; FOOT = ankle/foot/toe/heel.
#   8: left_hand   9: right_hand   10: left_foot   11: right_foot
_PART_12_EE = {
    'left wrist': 8, 'left hand': 8,
    'left finger0': 8, 'left finger1': 8, 'left finger2': 8, 'left finger3': 8, 'left finger4': 8,
    'right wrist': 9, 'right hand': 9,
    'right finger0': 9, 'right finger1': 9, 'right finger2': 9, 'right finger3': 9, 'right finger4': 9,
    'left ankle': 10, 'left foot': 10, 'left toe': 10, 'left toe end': 10, 'left heel': 10,
    'right ankle': 11, 'right foot': 11, 'right toe': 11, 'right toe end': 11, 'right heel': 11,
}
_CANON_TO_PART_12 = {**_CANON_TO_PART_8, **_PART_12_EE}

PART_12_NAMES = PART_8_NAMES + ['left_hand', 'right_hand', 'left_foot', 'right_foot']


def canonical_to_part12(canon_name: str) -> int:
    """Map canonical joint name to 12-part index (EE-token variant). -1 if unassigned."""
    return _CANON_TO_PART_12.get(canon_name, -1)


# ── K-sensitivity taxonomies (rebuttal): coarse K=4 and proximal/distal K=12 ──
# Nested hierarchy K=4 subset K=8 subset K=12(PD). All derived from _CANON_TO_PART_8
# (same canonical names, re-bucketed) so NO new labelling is needed.

# K=4 coarse: merge the 8 groups -> {torso(+tail), head/neck, arms, legs}.
_PART8_TO_PART4 = {0: 0, 1: 0, 7: 0,   # lower/upper torso + tail -> torso
                   2: 1,               # head_neck
                   3: 2, 4: 2,         # left/right arm -> arms
                   5: 3, 6: 3}         # left/right leg -> legs
_CANON_TO_PART_4 = {n: _PART8_TO_PART4[p] for n, p in _CANON_TO_PART_8.items()}
PART_4_NAMES = ['torso', 'head_neck', 'arms', 'legs']


def canonical_to_part4(canon_name: str) -> int:
    """Map canonical joint name to coarse 4-part index. -1 if unassigned."""
    return _CANON_TO_PART_4.get(canon_name, -1)


# K=12 proximal/distal: split each of the 4 limbs at the elbow/knee.
#  3 L_upper_arm  4 L_lower_arm  5 R_upper_arm  6 R_lower_arm
#  7 L_thigh      8 L_shank      9 R_thigh     10 R_shank    11 tail
_ARM_PROX = {'clavicle', 'shoulder', 'upper arm', 'elbow', 'wing1', 'wing2'}
_LEG_PROX = {'upper leg', 'knee', 'horse link', 'leg1', 'leg2'}


def _pd_index(name: str, p8: int) -> int:
    seg = name.split(' ', 1)[1] if ' ' in name else name  # strip 'left '/'right '
    if p8 == 3:  return 3 if seg in _ARM_PROX else 4
    if p8 == 4:  return 5 if seg in _ARM_PROX else 6
    if p8 == 5:  return 7 if seg in _LEG_PROX else 8
    if p8 == 6:  return 9 if seg in _LEG_PROX else 10
    if p8 == 7:  return 11                                 # tail
    return p8                                              # 0,1,2 unchanged


_CANON_TO_PART_12_PD = {n: _pd_index(n, p) for n, p in _CANON_TO_PART_8.items()}
PART_12_PD_NAMES = ['lower_torso', 'upper_torso', 'head_neck',
                    'left_upper_arm', 'left_lower_arm', 'right_upper_arm', 'right_lower_arm',
                    'left_thigh', 'left_shank', 'right_thigh', 'right_shank', 'tail']


def canonical_to_part12_pd(canon_name: str) -> int:
    """Map canonical joint name to proximal/distal 12-part index. -1 if unassigned."""
    return _CANON_TO_PART_12_PD.get(canon_name, -1)


def canonical_to_part(canon_name: str, num_parts: int = 8) -> int:
    """Dispatch to the K in {4, 8, 12} part taxonomy for attention supervision.
    num_parts=12 uses the proximal/distal split (PART_12_PD_NAMES); the legacy
    end-effector K=12 remains available via canonical_to_part12()."""
    if num_parts == 4:
        return canonical_to_part4(canon_name)
    if num_parts == 12:
        return canonical_to_part12_pd(canon_name)
    return canonical_to_part8(canon_name)
