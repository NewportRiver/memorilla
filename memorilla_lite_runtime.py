"""Qualified, model-free runtime identities for Memorilla-Lite Stage B."""
from pathlib import Path

HOME = Path.home()
QUALIFIED_PYTHON = HOME / ".cache/memorilla-lite/LITE-008D-R4/venv/bin/python"
DECODER = HOME / ".cache/memorilla-lite/LITE-008Y/model"
DECODER_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DECODER_HASHES = {
    "config.json": "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a",
    "model.safetensors": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}
PROJECTION = HOME / ".cache/memorilla-lite/LITE-008W-R3/projection_selected.pt"
PROJECTION_SHA256 = "1d9d006799b8f80cfc52a15b489b7caa4d68525b2677fe5aadcd37af6ed6ed85"
ENCODER_IDENTITY = "pinned MiniLM encoder identity is manifest-bound"
BASIS = HOME / ".cache/memorilla-lite/standalone-mission/contrastive-v1/g4-corrected/training-basis-individual.json"
LEDGER = HOME / ".cache/memorilla-lite/LITE-008Z-update-ledger.json"
MANIFEST = "docs/memorilla-lite/audits/LITE-008-STAGE-B-LATENT-MANIFEST.json"
OPTIMIZER_PROTOCOL = "docs/memorilla-lite/audits/LITE-008-STAGE-B-OPTIMIZER-PROTOCOL.json"
