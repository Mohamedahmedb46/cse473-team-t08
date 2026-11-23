"""Training loops and entry points.

Every training script should: seed (src.utils.seed), open a RunRecord, resume
from the newest checkpoint if one exists (src.utils.checkpoint), checkpoint
regularly to Drive, and finish the record, so a Colab disconnect loses at most
a few minutes of work and every run - failed ones too - leaves a JSON record.
"""
