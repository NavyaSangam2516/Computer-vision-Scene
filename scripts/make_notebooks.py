"""
Turn notebooks/*.py (cells separated by '# %%', markdown cells by '# %% [markdown]') into .ipynb files
you can import on Kaggle (File -> Import Notebook) or open in VS Code / Jupyter.

    python scripts/make_notebooks.py          (Linux Mint: python3)
No extra package needed.
"""
import glob
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
NB_DIR = os.path.join(HERE, '..', 'notebooks')


def to_cells(text):
    cells = []
    for block in re.split(r'^# %%', text, flags=re.M)[1:]:
        header, _, body = block.partition('\n')
        body = body.strip('\n')
        if '[markdown]' in header:
            lines = [l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n')]
            cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': '\n'.join(lines)})
        else:
            cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                          'outputs': [], 'source': body})
    for c in cells:   # nbformat stores source as a list of lines
        src = c['source'].split('\n')
        c['source'] = [l + '\n' for l in src[:-1]] + [src[-1]]
    return cells


for py in sorted(glob.glob(os.path.join(NB_DIR, '[0-9]*.py'))):
    nb = {'nbformat': 4, 'nbformat_minor': 5,
          'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                       'language_info': {'name': 'python'}},
          'cells': to_cells(open(py, encoding='utf-8').read())}
    out = py[:-3] + '.ipynb'
    json.dump(nb, open(out, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('wrote', os.path.relpath(out))
