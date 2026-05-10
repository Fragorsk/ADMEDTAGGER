import re
import os
import sys
import glob
import subprocess
import pandas as pd

CLINICAL_TYPES = ["usg", "wywiad", "patomorfologia", "onkologia", "echo"]
MODELS = ["distilbert", "herbert", "biobert"]
######################################################
###         INFERENCE
######################################################
for clinical_type in CLINICAL_TYPES:
    for model in MODELS:
            arguments = ["--model", model, "--dataset", clinical_type]
            subprocess.run(['python', 'medtager_trainer2.py'] + arguments)