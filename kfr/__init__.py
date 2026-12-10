"""Keyframe registration: online monocular endoscopy depth with a stable scale, on top of Endo3R."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = ROOT / 'checkpoints'
DATA = ROOT / 'data'
OUTPUTS = ROOT / 'outputs'

sys.path[:0] = [str(ROOT / 'Endo3R'), str(ROOT / 'Endo3R' / 'croco')]
