"""Download the Tatoeba sentence exports (about 27 MB) into data_dl/, then build the sentence pairs.

    python download_data.py        ->  data_dl/*.bz2, pairs_train.tsv, pairs_test.tsv

Tatoeba (https://tatoeba.org) sentences are licensed CC-BY 2.0 FR. Tatoeba keeps growing, so your pairs may differ
slightly from the ones used in the video.
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DL = HERE / "data_dl"
FILES = ["cmn/cmn_sentences.tsv.bz2", "cmn/cmn-eng_links.tsv.bz2", "eng/eng_sentences.tsv.bz2"]

DL.mkdir(exist_ok=True)
for f in FILES:
    out = DL / Path(f).name
    if not out.exists():
        print("downloading", f, flush=True)
        urllib.request.urlretrieve(f"https://downloads.tatoeba.org/exports/per_language/{f}", out)
subprocess.run([sys.executable, str(HERE / "prep.py"), str(DL)], check=True)
