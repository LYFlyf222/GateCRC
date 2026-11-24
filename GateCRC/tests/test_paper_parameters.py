import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'configs'/'final'
def test_exact_cross_model_settings():
 q=json.loads((ROOT/'qwen.json').read_text())
 l=json.loads((ROOT/'llama31.json').read_text())
 a=json.loads((ROOT/'llama2.json').read_text())
 assert (q['internal_threshold'],q['semantic_threshold'],q['crc_strength'],q['crc_layers'])==(0.8029761904761904,0.9982699194588096,0.15,list(range(13,20)))
 assert (l['internal_threshold'],l['semantic_threshold'],l['crc_strength'],l['crc_layers'])==(0.959126984126984,0.7753265755097516,0.15,list(range(11,18)))
 assert (a['internal_threshold'],a['crc_strength'])==(0.8555,0.05)
 assert a['crc_layers'] is None
