"""Validate the deployed U-PIG checkpoint (MODELS_DIR, default models/xaiv7) and exercise inference in every mode.

Run from the repository root after installing requirements:
    python tools/verify_model_bundle.py
    python tools/verify_model_bundle.py models/xaiv6     # check another model folder (xaiv8, xaiv5)
"""
from pathlib import Path
import sys
import tempfile

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import ROOT, Settings
from app.upig_model import UPIGDetector

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Settings.from_env().models_dir
if not folder.is_absolute():
    folder = ROOT / folder
model = UPIGDetector(folder, torch.device('cpu'))
print('FOLDER:', folder)
print('ARCHITECTURE:', model.model_version, f'({model.model_key})', '| epoch', model.epoch, '| hparams', model.hparams)
print('THRESHOLDS:', model.thresholds)
print('VISUAL CAPS:', model.visual_caps, '| image-only threshold:', model.image_only_threshold)
print('VAL F1:', model.val_f1)
print('CHECKPOINT SHA256:', model.checkpoint_sha256)

login_html = ('<html><head><title>Test</title></head><body><form method="post" action="/submit">'
              '<input type="text" name="user"/><input type="password" name="pass"/>'
              '<button>Sign in</button></form></body></html>')
with tempfile.TemporaryDirectory() as tmp:
    shot = Path(tmp) / 'screenshot.png'
    im = Image.new('RGB', (1440, 900), 'white')
    ImageDraw.Draw(im).rectangle((520, 250, 920, 650), outline='black', width=4)
    im.save(shot)
    cases = [('https://example.org/', None, None, 'url'),
             ('https://example.org/login', login_html, None, 'url_html'),
             ('https://example.org/login', None, shot, 'url_image'),
             ('https://example.org/login', login_html, shot, 'full')]
    for url, html, image, expected in cases:
        result = model.predict(url, html, image)
        assert result['mode'] == expected, (expected, result)
        assert 0.0 <= result['phishing_probability'] <= 1.0
        print('PREDICT:', expected, result)
print('MODEL VERIFICATION PASS')
