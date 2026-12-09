import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.lite_g4_jvp import *
sys.argv=['lite_g4_jvp.py','projected_B']
main()
