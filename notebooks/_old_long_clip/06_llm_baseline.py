# %% [markdown]
# # 06 · Multimodal LLM baseline (Part 3)
# Send 1 frame per second (with timestamps and the red line drawn) minute by minute to Gemini or Claude,
# ask the same question, add up the answers. Compare error, **cost** and **time** with your pipeline.
#
# **Kaggle accelerator: None, Internet On.** Add your key in *Add-ons → Secrets*: `GEMINI_API_KEY` and/or
# `ANTHROPIC_API_KEY`. Inputs: `cv-scene-videos`, `cv-scene-code`, `cv-scene-gt`.

# %%
import subprocess, sys, os, glob
if os.path.exists('/kaggle/input'):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'google-genai', 'anthropic'], check=False)
CODE = glob.glob('/kaggle/input/**/cvproject.py', recursive=True) + glob.glob('../src/cvproject.py')
sys.path.insert(0, os.path.dirname(os.path.abspath(CODE[0])))
from cvproject import *

MAIN = find('main.mp4')
LINE_X = 960                  # same as before  <- CHANGE ME
gt = load_ground_truth(find('counts_main.csv'))
print(LLM_PROMPT)

# %% [markdown]
# ## 1. Choose the provider. Check the CURRENT model name and price per million tokens on the provider's site.

# %%
PROVIDER = 'gemini'           # 'gemini' or 'claude'
if PROVIDER == 'gemini':
    ASK, KEY, MODEL = ask_gemini, get_secret('GEMINI_API_KEY'), 'gemini-2.5-flash'   # <- current Flash model name
    PRICE_IN, PRICE_OUT = 0.0, 0.0     # <- FILL IN: $ per million input / output tokens from the pricing page
else:
    ASK, KEY, MODEL = ask_claude, get_secret('ANTHROPIC_API_KEY'), 'claude-haiku-5-5'
    PRICE_IN, PRICE_OUT = 0.0, 0.0     # <- FILL IN from the pricing page

# %% [markdown]
# ## 2. Try one minute first (cheap check that everything works)

# %%
test = llm_count(MAIN, ASK, KEY, MODEL, LINE_X, t_start=0, t_end=60, price_in=PRICE_IN, price_out=PRICE_OUT)
print(test['total'], f"{test['seconds']:.1f}s, ${test['cost_usd']:.4f}")

# %% [markdown]
# ## 3. The whole clip, 3 runs (LLM answers vary: report the spread)

# %%
runs = []
for k in range(3):
    r = llm_count(MAIN, ASK, KEY, MODEL, LINE_X, price_in=PRICE_IN, price_out=PRICE_OUT)
    runs.append(r)
    json.dump(r, open(f'{RESULTS}/llm_main_run{k}.json', 'w'), indent=1)
json.dump(runs[0], open(f'{RESULTS}/llm_main.json', 'w'), indent=1)

rows = {'Ground truth (hand)': count_table(gt)}
for k, r in enumerate(runs):
    rows[f'LLM run {k}'] = llm_events_table(r)
print(results_table(rows, extra={'seconds': {f'LLM run {k}': round(r['seconds']) for k, r in enumerate(runs)},
                                 'cost $': {f'LLM run {k}': round(r['cost_usd'], 4) for k, r in enumerate(runs)}}))

# %% [markdown]
# ## 4. One variation: 2 frames per second (more cost, fewer missed crossings?)

# %%
RUN_2FPS = False
if RUN_2FPS:
    r2 = llm_count(MAIN, ASK, KEY, MODEL, LINE_X, every_s=0.5, chunk_s=30, price_in=PRICE_IN, price_out=PRICE_OUT)
    json.dump(r2, open(f'{RESULTS}/llm_main_2fps.json', 'w'), indent=1)
    print(results_table({'Ground truth (hand)': count_table(gt), 'LLM 2 fps': llm_events_table(r2)}))

# %% [markdown]
# Limits to discuss: the LLM sees 1 frame/s, so it guesses crossings between frames; it cannot keep identities
# across calls (a bike crossing at 0:59→1:00 may be lost or double-counted); answers change between runs;
# it costs money per minute of video, while your pipeline is free once trained.
