# Plouf 0.6.2

<img src="docs/images/hero.svg" alt="Plouf: 95.1 tok/s on average, 15.8% faster than Splash 1.9.1, 183 duels won out of 200" width="100%">

<a href="Install-Plouf.zip"><img src="docs/images/install.svg" alt="One-click install: download, double-click, done" width="100%"></a>

A 35-billion-parameter model that writes faster than you read, on a Mac mini, without telling anyone what you
asked. Plouf is tuned for one thing: **writing fast, one conversation at a time**.

**[Install](#install-in-one-click) · [Live](#live-the-engine-with-its-hood-open) · [The match](#the-match) · [MoHP](#mohp-two-fortune-tellers-beat-one) · [CASPEeR](#caspeer-making-unnecessary-computations-disappear) · [PEAK](#peak-focusing-a-telescope-to-train-an-ai) · [The graveyard](#the-graveyard-of-ideas) · [Docs](#documentation)**

<img src="docs/images/live.gif" alt="The Live page while Plouf writes: speed, cycles, memory, traffic, temperatures" width="100%">

<sub>Live, recorded while Plouf writes. A real M6 Mac mini and the real model. Numbers are not staged.</sub>

## Install in one click

Download **[Install-Plouf.zip](Install-Plouf.zip)**, open it, and double-click **Install Plouf.command**.

It checks the Mac, fetches the sources, builds the engine and the app, and puts Plouf in Applications. It takes a
few minutes, never asks for an administrator password, and moves any previous version to the Trash.

The same thing in Terminal, in one line:

```sh
git clone git@github.com:MalphasXIII/Plouf.git Plouf-0.6.2 && ./Plouf-0.6.2/install.command
```

| You need | Because |
|---|---|
| An Apple Silicon Mac with macOS 27 | the engine is written for Metal 4 |
| Xcode 26 or later, opened once | Plouf is built on your Mac |
| Python 3.12, 3.13 or 3.14 | the server runs on it |
| Access to this repository | it is private: `brew install gh && gh auth login` signs the Mac in |

macOS blocks a downloaded script the first time: **System Settings › Privacy & Security › Open Anyway**.
Then pick a model on the **Models** page and press **Start**.

## Live: the engine with its hood open

Every second, what the engine and the Mac are doing: tokens, watts, temperatures, memory and SSD traffic.
Click to freeze a moment, press `Esc` to come back to now.

<img src="docs/images/live-cycles.webp" alt="One cycle opened: its duration and the tree of guessed words, accepted or left out" width="100%">

<sub>**A single cycle, opened up.** Every guessed word, who guessed it, how sure they were, and what the big model made of it.</sub>

<table>
<tr>
<td width="50%"><img src="docs/images/live-memory.webp" alt="Memory, square by square" width="100%"><br><sub><b>Memory</b>, square by square.</sub></td>
<td width="50%"><img src="docs/images/live-all.webp" alt="Every metric Plouf can read" width="100%"><br><sub><b>All metrics</b>: everything Plouf can read.</sub></td>
</tr>
<tr>
<td><img src="docs/images/chat.webp" alt="Chat with Live beside it" width="100%"><br><sub><b>Chat</b>, with Live beside it: ⌥⌘L.</sub></td>
<td><img src="docs/images/chat-light.webp" alt="Chat in the light look" width="100%"><br><sub><b>Light</b>: white, gray and gold.</sub></td>
</tr>
<tr>
<td><img src="docs/images/server.webp" alt="The Server page and the engine options" width="100%"><br><sub><b>Server</b>: status, address, engine options.</sub></td>
<td><img src="docs/images/models.webp" alt="The Models page" width="100%"><br><sub><b>Models</b>: download one or pick your own.</sub></td>
</tr>
</table>

More in [Live](docs/live.md).

## The match

<img src="docs/images/match.svg" alt="Speed by language and mode: Plouf 95.1 tok/s, Splash 1.9.1 81.8 tok/s, 15.8% faster" width="100%">

<img src="docs/images/duels.svg" alt="One dot per duel: Plouf wins 183 of 200; the lead runs from about −20 to +50%, 16% in the middle" width="100%">

The protocol was frozen before the first measurement. Splash is the excellent engine Plouf started from: beating it
by 1% was already hard work.

<details>
<summary>The numbers as tables, and the previous match</summary>

M6 Mac mini, 12 GPU cores, 32 GB, macOS 27.2, temperature 1, top_p 0.95, top_k 20, versions taking turns.
Higher is better.

| tok/s | Overall | French | English | Thinking on | Thinking off | Lead (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **Splash 1.9.1 (reference)** | **81.8** | 79.6 | 84.2 | 87.1 | 75.9 | |
| **Plouf 0.5.5** | **95.1** | 93.0 | 97.3 | 98.3 | 91.3 | **+15.8%** [+13.9, +17.7] |

Plouf 0.5.4 was measured on other prompts, easier to guess. Compare the leads of the two tables, not their speeds.

| tok/s | Overall | French | English | Thinking | Code | Lead (95% CI) |
|---|---:|---:|---:|---:|---:|---|
| **Splash 1.9.0 (reference)** | **97.8** | 70.9 | 87.4 | 130.2 | 130.0 | |
| **Plouf 0.5.4** | **113.8** | 89.7 | 98.9 | 140.6 | 147.5 | **+15.2%** [+12.5, +17.9] |

Plouf 0.6.0 keeps the decoding engine of 0.5.5, and 0.6.2 adds [Folio](#folio-one-page-per-entry). The match was not
replayed with them.

</details>

## How it works

<img src="docs/images/engine.svg" alt="The app, the web page and agents talk to the Metal engine, which guesses then verifies" width="100%">

<img src="docs/images/cycle.svg" alt="One cycle: guessed words, verified in a single pass, most kept and one corrected" width="100%">

### MoHP: two fortune tellers beat one

<img src="docs/images/mohp.svg" alt="MoHP: DFlash2 and MTP vote on the first word; +5.93% and +3.80% throughput measured" width="100%">

If the first word is wrong, everything after it is wasted. So that is where Plouf asks for a second opinion.
[Paper and data](https://github.com/MalphasXIII/MoHP---Mixture-of-Heterogenous-Predictors).

### CASPEeR: making unnecessary computations disappear

<img src="docs/images/caspeer.svg" alt="CASPEeR: 248,320 tokens screened in 2 bits, at most 2,048 rescored in 6 bits; +7.84% and +7.61%" width="100%">

Scoring 248,320 tokens to pick one is reading the whole phone book to call your mother.
[Paper and data](https://github.com/MalphasXIII/CASPEeR).

### Folio: one page per entry

At every cycle, Qwen 4 looks up about fifty entries in a 12 GB table left on the SSD, and MLX stores each one in
three pieces. Folio keeps a copy where every entry sits whole on one page: one read instead of three, and the GPU
hardly waits for the disk any more.

| 192 pairs, same texts word for word | Plouf 0.6.0 | Plouf 0.6.2, with Folio | Gain (95% CI) |
|---|---:|---:|---|
| tok/s, higher is better | 110.28 | **111.71** | **+1.30%** [+1.04, +1.49] |

It is for Qwen4-35B-A3B only, takes 13 GB of disk, builds itself in seconds at the first start, and turns off in
the Engine options. [Details, in French](docs/decodage.md#folio--la-table-de-qwen-4-sur-une-seule-page).

### What each idea brings

<img src="docs/images/steps.svg" alt="Tokens a cycle, cycle time and speed at each step, from 101.4 to 114.1 tok/s" width="100%">

<img src="docs/images/budget.svg" alt="Time of a cycle: experts 12.2 ms, projections 6.9, hyper-connections 2.7, vocabulary 1.6, everything else 5" width="100%">

## PEAK: focusing a telescope, to train an AI

<img src="docs/images/peak.svg" alt="Gain of two LoRAs by learning rate, with their control runs" width="100%">

The MTP layer that ships with Plouf was retrained on this very Mac mini. Finding the right learning rate usually
means trying them all. This method comes from astronomy: you do not hunt for focus, you calculate it.
[Paper and data](https://github.com/MalphasXIII/Peak).

## The graveyard of ideas

<img src="docs/images/graveyard.svg" alt="Ten ideas tried without a proven gain, each with its measurement" width="100%">

A fast engine is mostly a pile of ideas that did not work. They rest here so that nobody digs them up by accident.
The full list is in [Measurements](docs/performance.md#essais-sans-gain).

## Five days

<img src="docs/images/timeline.svg" alt="Plouf versions from 22 to 26 December 2026" width="100%">

## Good to know

- These numbers hold for one model and one machine. Other models keep the ordinary settings.
- Fast screening could in principle drop a token. No visible effect in the measurements made: a measured
  equivalence, not a proof.
- Expect about 1 GB more memory, and 9 ms more before the first token of a short prompt.
- The quality of the text is the model's own. At temperature 1 it makes mistakes in French; 0.6 clearly
  reduces them.

## From the command line

macOS 27 or later, Python 3.12 to 3.14, and Xcode 26 or later with a Metal 4 compiler that knows `uint4b_format`.

```sh
make -j4
./plouf --version
```

The measured setup, with the model's files already on the Mac:

```sh
./plouf serve \
  --model local/Qwen4-35B-A3B-oQ3h-mtp \
  --model-dir "$HOME/.omlx/models/Jundot/Qwen4-35B-A3B-oQ3h-mtp" \
  --max-memory 24G --max-context 256K \
  --max-concurrent-requests 1
```

Without local files, `--model Jundot/Qwen4-35B-A3B-oQ3h-mtp` downloads them. The first start also downloads the
DFlash2 drafter if needed, and prepares the GPU programs.

Once `Ready` shows:

| To | Address or command |
|---|---|
| Chat | <http://127.0.0.1:8050> |
| Connect an OpenAI client | `http://127.0.0.1:8050/v1` |
| See the status | `curl -fsS http://127.0.0.1:8050/status` |
| Start an agent | `./plouf hermes`, `claude`, `opencode`, `codex` or `pi` |
| Stop | Ctrl+C |

`--port 8000` changes the port. Two models of this size do not fit together in 32 GB. Read
[Security](SECURITY.md) (French) before opening the server to your network.

## Settings

**There is nothing to tune.** When Plouf recognizes the measured model and gets `--max-concurrent-requests 1`, it
turns on the fastest settings and says so at startup: `Fastest measured settings · on`.

The **Engine options**, in the app's Server page and on the web page, change the engine and restart it. Choices are
kept. A `PLOUF_*` variable given at startup wins and locks its option.

```sh
PLOUF_FAST=0 ./plouf serve …    # ordinary settings
PLOUF_STATS=1 ./plouf serve …   # detailed statistics in /status
```

`./plouf serve --help` lists the server's options, described in [Server](docs/server.md).

### Choosing the MTP layer

The **MTP layer** menu offers three versions of the layer that helps guess the next words:

| Choice | What it is |
|---|---|
| Original | the model's own layer, as in 0.5.4 |
| Retrained, rank 8 | retrained with a small LoRA, merged |
| **Retrained, rank 32** (default) | retrained with a big LoRA, merged |

Only the guesses change: the big model still verifies every word. See
[Fast decoding](docs/decodage.md#la-couche-mtp-réentraînée).

## Models

Plouf reads MLX and GGUF models of several families: Qwen 3.6, 3.8 and 4, Inkling 2, Muse Glimmer, Flint, Ornith,
Ternary Bonsai. Some places to start:

| Model | Mac with at least | For `--model` |
|---|---|---|
| Qwen4-35B-A3B | 16 GB | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q2_K_XL` |
| Qwen4-35B-A3B | 24 GB | `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M` |
| Qwen3.8-27B | 24 GB | `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` |
| Qwen3.8-27B | 36 GB | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` |

Only Qwen4-35B-A3B oQ3h went through the match. Formats are detailed in [Models](docs/models.md).

## Documentation

| Page | What is in it |
|---|---|
| [Fast decoding](docs/decodage.md) (French) | What Plouf adds, and every `PLOUF_*` variable |
| [Measurements](docs/performance.md) (French) | Speed, accuracy, quality, ideas without a gain |
| [Versions](docs/versions.md) (French) | History since 0.1.0 |
| [Live](docs/live.md) (French) | Live measurements, cycles, comparison |
| [Server](docs/server.md) | Options, memory, cache, agents |
| [API](docs/api.md) | Endpoints, fields, errors |
| [Models](docs/models.md) | Formats, drafters, vision, templates |
| [Internals](docs/internals.md) | How the engine is built |
| [Tests](docs/validate.md) and [benchmarks](benchmarks/README.md) (French) | Checking and measuring |
| [Contributing](CONTRIBUTING.md) (French) | Rules for code and measurements |

The figures on this page are drawn by [readme_figures.py](dev/tools/readme_figures.py).

## Origin and license

Plouf is an independent project, derived from IncoAI's Splash 1.9.1 engine under the
[Apache 2.0 license](LICENSE). See [NOTICE](NOTICE) and the [third-party notices](THIRD_PARTY_NOTICES). Model
weights keep their own licenses.
