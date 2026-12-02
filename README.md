# HandCoach AI — a poker decision-analysis engine with a solver and an AI coach

*[Leer en español](README.es.md)*

HandCoach AI analyses a player's PokerStars hand histories and tells them **where they are losing money, why, and what
to train**. Underneath, it is a decision-analytics product: separating good decisions from good outcomes, comparing
behaviour against a population and a theoretical optimum, and only reporting findings that are statistically and
economically meaningful.

> This is a **showcase** repository. The full product (≈20k lines of Python, 80 automated tests) is private because it
> is being prepared as a SaaS. Here you will find the architecture, the main design decisions, screenshots and two
> self-contained modules with their tests: the **leak engine** and the **AI number guard**.

![Leaks screen](docs/images/leaks.png)

## The problem

Poker results are extremely noisy: a correct decision can lose and a wrong one can win. Most tools either show
hundreds of statistics without context, or use an LLM that reads hands and produces generic advice. Both fail the
player in the same way: they cannot tell **"you play this differently from others"** apart from
**"you play this wrong"**.

## What the product does

| Area | What it does |
|---|---|
| **Import** | Deterministic parser for PokerStars hand histories (≈54,000 hands in the author's database), folder watcher while playing. |
| **Own GTO solver** | Discounted CFR (DCFR) vectorised with NumPy/Numba; solves each hand street by street in the background and returns EV and action frequencies. |
| **Leaks** | The 3 leaks that cost the most, what the player does well, and what is still under review. Preflop uses reference range tables; postflop is confirmed by the solver (see below). |
| **Trainer** | Exercises built from the player's own real hands, compared with the reference tables (preflop) or the solver (postflop). |
| **Progress** | Before/after since the player started studying each leak, with sample-size and reliability indicators. |
| **AI Coach** | An LLM with tool use that answers questions by querying the player's own data. It never computes numbers itself. |

## How the leak engine works (postflop)

The first version ranked situations by **results** (bb won vs. the population in the same spot). That mixes luck and
skill, and it flagged spots where the player simply played *differently* from a weak population. The new engine
separates three questions:

```mermaid
flowchart LR
    A[Hand histories] --> B[Parser]
    B --> C[One row per postflop decision<br/>street, pot type, position, aggressor,<br/>bet faced, action, size, hand strength]
    C --> D{Candidates<br/>player vs. pool in the same spot<br/>z ≥ 2.6, ≥ 8 pp, n ≥ 30}
    D -->|top 3 by impact| E[Random sample of the player's hands<br/>in that spot → solver queue]
    E --> F{Mean EV loss per decision<br/>bootstrap 90% CI}
    F -->|loss ≥ 0.5 bb and CI clear| G[Confirmed leak<br/>cost = mean loss × decisions]
    F -->|loss ≈ 0| H[You play it well]
    F -->|unclear| E
    G --> I[LLM explains it<br/>from computed facts only]
```

Key decisions:

- **Decisions, not hands.** Each postflop action is a row with its context. Different spots (e.g. BTN vs BB SRP and
  BTN vs BB 3-bet pot) are never mixed.
- **Population difference is only a hint.** A candidate is a spot where the player's frequency differs reliably from
  the pool. It goes to the solver; it is not shown as a leak.
- **Unbiased sampling.** The solver reviews hands drawn **at random** within the spot, without looking at the result.
  Hands the player sent to the solver because they lost a big pot are excluded, otherwise the cost would be inflated.
- **EV, not results.** Cost = solver EV loss (best action − action taken). Mixed strategies count as 0: if the solver
  also plays that action at least 10 % of the time, it is not an error.
- **Compute budget.** A normal user can solve about 15 hands a day, so only the top 3 candidates are reviewed at once.
  The engine decides with 5 hands when the result is clear and asks for 3 more (up to 12) only when it is doubtful.
- **Other safeguards.** Results capped at ±30 bb per hand so a single cooler cannot create a leak. Squeezes,
  open-shoves and stacks under 50 bb effective are excluded from the preflop tables, which assume 100 bb and standard
  opens.

**First real result:** after one night of solving (297 hands) the solver confirmed that three spots flagged as
"different from the pool" are actually played **correctly** (e.g. c-betting the flop in position more often than the
pool: 77 % vs 65 %). Those would have been false positives in the previous version.

Code: [`src/leak_engine.py`](src/leak_engine.py) · tests: [`tests/test_leak_engine.py`](tests/test_leak_engine.py)

## The AI Coach: tool use with a number guard

![Coach](docs/images/coach.png)

- The LLM (Anthropic API) answers by calling tools that wrap the existing engines: leaks, a leak in detail, hand
  search, one hand, the solver result, a rival's HUD, progress, the reference ranges, and a short memory.
- The answer has a **fixed structure**: *what your data says* (every figure with its source), *what I think is
  happening* (labelled as interpretation) and *what I would do* (a closed list of actions rendered as buttons).
- **Number guard.** Every number in "what your data says" must appear, or be a rounding, in a tool output from that
  question. If not, the model gets one chance to correct it; if it insists, the line is shown as *unverified*.
- Cost control: at most 6 tool rounds per question, prompt caching, real token usage logged and per-plan quotas.

Code: [`src/llm_guard.py`](src/llm_guard.py) · tests: [`tests/test_llm_guard.py`](tests/test_llm_guard.py)

## More screens

| Trainer | Progress |
|---|---|
| ![Trainer](docs/images/trainer.png) | ![Progress](docs/images/progress.png) |

## Stack

Python 3.13 · Streamlit · SQLite · pandas · NumPy / Numba (solver) · Anthropic API (tool use, prompt caching) ·
pytest · Playwright (visual checks) · Docker (server mode).

## How it was built

Product, rules and priorities are mine: what counts as a leak, what is reliable enough to show, the UX (in Spanish,
for beginner/intermediate players) and the business model. I built it with an AI coding assistant (Claude) as pair
programmer, following an explicit process: audit, then a sketch of each screen, then implementation, automated tests,
a visual check with Playwright and a review with real data before every release.

## Run the showcase tests

```bash
pip install -r requirements.txt
pytest -q
```

The two modules run on synthetic data. Code comments are in Spanish, because the product targets the Spanish market.

---
© Marc Flores. All rights reserved. The code is shown for evaluation purposes only.
