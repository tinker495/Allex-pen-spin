"""Repository locations. Every path can be overridden by the callers that use it."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("ALLEX_PEN_SPIN_ROOT", Path(__file__).resolve().parents[2]))

ALLEX_MODEL_DIR = REPO_ROOT / "third_party/allex_model"
ALLEX_MJCF = ALLEX_MODEL_DIR / "mjcf/ALLEX.xml"
ALLEX_URDF = ALLEX_MODEL_DIR / "urdf/ALLEX.urdf"
ALLEX_MESH_DIR = ALLEX_MODEL_DIR / "meshes"

DEX5S_DIR = REPO_ROOT / "third_party/unitree_dex5s_pen_spin"
DEX5S_CLIP_DIR = DEX5S_DIR / "data/pen_spin"
DEX5S_SYSID = DEX5S_DIR / "src/unitree_dex5s_pen_spin/assets/dex5s_sysid_v2.json"

GENERATED_ASSET_DIR = REPO_ROOT / "assets/generated"
HAND_MJCF = GENERATED_ASSET_DIR / "allex_right_hand.xml"
PEN_SCENE_MJCF = GENERATED_ASSET_DIR / "allex_right_hand_pen_scene.xml"
HAND_URDF = GENERATED_ASSET_DIR / "allex_right_hand.urdf"

CLIP_DIR = REPO_ROOT / "data/allex_pen_spin"
DOCS_DIR = REPO_ROOT / "docs"
