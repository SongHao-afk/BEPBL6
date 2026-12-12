"""Validate the deployed model bundle and exercise inference.

Run from repository root after installing requirements.
"""
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.upig_model import UPIGDetector

root=Path(__file__).resolve().parents[1]
model=UPIGDetector(root/'models',torch.device('cpu'))
for url,html in [('https://example.org/',None),
                 ('https://example.org/login','<html><title>Test</title><form method="post" action="/submit"><input type="password"/></form></html>')]:
    print('PREDICT:',model.predict(url,html,None))
print('MODEL VERIFICATION PASS')
