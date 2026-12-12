# Evaluation of all runs (2026-11-25)

One trained agent against three copies of a bot, 8 VP to win, no dev cards. The agent's seat rotates,
so all four of a run's networks play equally. Policies pick their most likely move. Equal strength = 25%.

- Final checkpoints: 400 games per match-up. Earlier checkpoints: 200. The same game seeds are used for every run.
- 95% margin on a win rate: about ±3 points near 90%, ±2 near 4%. `±` on VP is a 95% margin over games only.
- **Margins ignore training randomness.** Every arm except `baseline` has one training seed.
- Runs without `notrade` in the name trained and play with trading on. Random, weighted and victory_point bots accept
  about half of all offers, so compare them with no-trading runs using the offers-disabled table.
- Runs differ in length (200, 500 or 1000 iterations). Learning-curve columns show the saved checkpoint at or just before that iteration.
- `settle`, `road`: built after setup. `production`: expected cards per roll after setup. `types`: resource types covered after setup (of 5).

## Final checkpoints (win rate vs 3 copies of each bot)

| run | iter | random | weighted | victory_point | value | VP vs value |
|---|---|---|---|---|---|---|
| notrade_long_s0 | 999 | 98% | 92% | 93% | 5.5% | 3.81 ±0.16 |
| ctrl500_notrade_s0 | 499 | 98% | 93% | 90% | 2.8% | 3.60 ±0.14 |
| prod03_notrade_s0 | 499 | 99% | 92% | 90% | 3.5% | 3.59 ±0.15 |
| prod03_lmbda97_notrade_s0 | 499 | 96% | 90% | 89% | 2.8% | 3.58 ±0.14 |
| lmbda97_notrade_s0 | 499 | 96% | 87% | 89% | 4.2% | 3.51 ±0.16 |
| prod03_div03_notrade_s0 | 499 | 98% | 94% | 88% | 2.8% | 3.43 ±0.14 |
| prod03_div03_lmbda99_notrade_s0 | 499 | 95% | 83% | 82% | 1.8% | 3.42 ±0.13 |
| trade02_long_s0 | 999 | 98% | 94% | 95% | 3.8% | 3.35 ±0.15 |
| bots_vp_long_s0 | 999 | 98% | 95% | 94% | 0.5% | 3.22 ±0.13 |
| bots_value_s0 | 199 | 37% | 24% | 27% | 0.2% | 2.87 ±0.09 |
| bots_vp_s0 | 199 | 88% | 69% | 65% | 0% | 2.77 ±0.10 |
| lrdecay_s0 | 199 | 77% | 58% | 53% | 0% | 2.73 ±0.10 |
| baseline_s0 | 199 | 64% | 44% | 39% | 0% | 2.48 ±0.08 |
| baseline_s2 | 199 | 61% | 36% | 37% | 0% | 2.47 ±0.08 |
| baseline_s1 | 199 | 69% | 46% | 41% | 0% | 2.46 ±0.07 |

## Trading runs with offers disabled

| run | iter | random | weighted | victory_point | value | VP vs value |
|---|---|---|---|---|---|---|
| trade02_long_s0 | 999 | 98% | 88% | 85% | 4.0% | 3.39 ±0.15 |
| bots_vp_long_s0 | 999 | 97% | 88% | 86% | 0.5% | 3.24 ±0.13 |
| bots_value_s0 | 199 | 31% | 22% | 23% | 0% | 2.90 ±0.09 |
| bots_vp_s0 | 199 | 76% | 56% | 52% | 0.5% | 2.77 ±0.10 |
| lrdecay_s0 | 199 | 75% | 47% | 47% | 0.2% | 2.69 ±0.09 |
| baseline_s1 | 199 | 61% | 38% | 39% | 0.2% | 2.46 ±0.07 |
| baseline_s2 | 199 | 57% | 34% | 34% | 0% | 2.46 ±0.08 |
| baseline_s0 | 199 | 58% | 38% | 35% | 0% | 2.45 ±0.08 |

## Play against 3 value bots (per game)

| run | types at setup | bot types | production | settle | city | road | offers | turns |
|---|---|---|---|---|---|---|---|---|
| baseline_s0 | 3.12 | 4.73 | 0.38 | 0.11 | 0.34 | 2.65 | 15.82 | 70 |
| baseline_s1 | 2.98 | 4.72 | 0.39 | 0.06 | 0.37 | 2.13 | 15.55 | 69 |
| baseline_s2 | 3.15 | 4.74 | 0.36 | 0.11 | 0.32 | 2.37 | 15.72 | 70 |
| bots_value_s0 | 3.52 | 4.70 | 0.48 | 0.13 | 0.72 | 1.85 | 16.27 | 71 |
| bots_vp_long_s0 | 3.49 | 4.73 | 0.54 | 0.34 | 0.68 | 5.62 | 16.23 | 72 |
| bots_vp_s0 | 3.48 | 4.71 | 0.46 | 0.10 | 0.46 | 4.92 | 16.44 | 72 |
| ctrl500_notrade_s0 | 3.44 | 4.73 | 0.53 | 0.50 | 0.83 | 5.19 | 0.00 | 72 |
| lmbda97_notrade_s0 | 3.56 | 4.72 | 0.54 | 0.58 | 0.74 | 5.53 | 0.00 | 74 |
| lrdecay_s0 | 3.42 | 4.70 | 0.45 | 0.08 | 0.47 | 4.43 | 16.20 | 71 |
| notrade_long_s0 | 3.52 | 4.72 | 0.54 | 0.66 | 0.95 | 5.09 | 0.00 | 72 |
| prod03_div03_lmbda99_notrade_s0 | 3.62 | 4.71 | 0.53 | 0.44 | 0.78 | 4.54 | 0.00 | 73 |
| prod03_div03_notrade_s0 | 3.49 | 4.72 | 0.53 | 0.43 | 0.74 | 5.20 | 0.00 | 72 |
| prod03_lmbda97_notrade_s0 | 3.50 | 4.73 | 0.54 | 0.49 | 0.87 | 4.74 | 0.00 | 73 |
| prod03_notrade_s0 | 3.51 | 4.73 | 0.53 | 0.48 | 0.87 | 5.25 | 0.00 | 73 |
| trade02_long_s0 | 3.54 | 4.73 | 0.54 | 0.41 | 0.66 | 5.85 | 16.53 | 73 |

## Robber: steals from a clear leader / expected by chance, of all such steals (approximate z)

| run | vs victory_point | vs value |
|---|---|---|
| baseline_s0 | 583/645 of 1587 (-3.2) | 218/217 of 599 (+0.0) |
| baseline_s1 | 439/541 of 1315 (-5.7) | 211/210 of 578 (+0.1) |
| baseline_s2 | 495/522 of 1250 (-1.5) | 173/191 of 531 (-1.6) |
| bots_value_s0 | 712/676 of 1670 (+1.8) | 209/216 of 601 (-0.6) |
| bots_vp_long_s0 | 224/255 of 633 (-2.5) | 218/231 of 634 (-1.1) |
| bots_vp_s0 | 603/627 of 1536 (-1.2) | 216/221 of 622 (-0.4) |
| ctrl500_notrade_s0 | 371/346 of 871 (+1.7) | 223/231 of 636 (-0.7) |
| lmbda97_notrade_s0 | 354/360 of 914 (-0.4) | 250/240 of 668 (+0.8) |
| lrdecay_s0 | 552/710 of 1701 (-7.8) | 211/232 of 639 (-1.8) |
| notrade_long_s0 | 304/297 of 737 (+0.5) | 233/238 of 658 (-0.4) |
| prod03_div03_lmbda99_notrade_s0 | 381/388 of 951 (-0.5) | 204/224 of 628 (-1.7) |
| prod03_div03_notrade_s0 | 367/347 of 868 (+1.4) | 226/218 of 597 (+0.7) |
| prod03_lmbda97_notrade_s0 | 343/335 of 842 (+0.5) | 200/223 of 617 (-1.9) |
| prod03_notrade_s0 | 343/319 of 811 (+1.8) | 216/237 of 656 (-1.7) |
| trade02_long_s0 | 242/242 of 610 (-0.0) | 213/219 of 615 (-0.5) |

## Learning curve vs 3 victory_point bots (win rate / final VP)

| run | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_s0 | 28% / 4.6 | 39% / 5.6 | - | - | - | - | - | - | - | - |
| baseline_s1 | 40% / 5.6 | 41% / 5.6 | - | - | - | - | - | - | - | - |
| baseline_s2 | 31% / 5.4 | 37% / 5.4 | - | - | - | - | - | - | - | - |
| bots_value_s0 | 6.0% / 3.7 | 27% / 5.3 | - | - | - | - | - | - | - | - |
| bots_vp_long_s0 | 21% / 4.5 | 38% / 5.6 | 60% / 6.7 | 70% / 7.0 | 79% / 7.4 | 82% / 7.5 | 88% / 7.6 | 93% / 7.8 | 93% / 7.8 | 94% / 7.9 |
| bots_vp_s0 | 36% / 5.6 | 65% / 7.0 | - | - | - | - | - | - | - | - |
| ctrl500_notrade_s0 | 54% / 6.2 | 65% / 6.7 | 78% / 7.4 | 88% / 7.6 | 90% / 7.7 | - | - | - | - | - |
| lmbda97_notrade_s0 | 48% / 6.0 | 62% / 6.7 | 74% / 7.1 | 87% / 7.6 | 89% / 7.7 | - | - | - | - | - |
| lrdecay_s0 | 38% / 5.5 | 53% / 6.3 | - | - | - | - | - | - | - | - |
| notrade_long_s0 | 48% / 6.0 | 68% / 6.8 | 72% / 7.0 | 82% / 7.4 | 84% / 7.5 | 88% / 7.6 | 88% / 7.6 | 86% / 7.5 | 90% / 7.7 | 93% / 7.8 |
| prod03_div03_lmbda99_notrade_s0 | 57% / 6.6 | 70% / 6.9 | 68% / 7.0 | 75% / 7.2 | 82% / 7.5 | - | - | - | - | - |
| prod03_div03_notrade_s0 | 66% / 6.8 | 76% / 7.1 | 81% / 7.3 | 86% / 7.6 | 88% / 7.7 | - | - | - | - | - |
| prod03_lmbda97_notrade_s0 | 62% / 6.7 | 72% / 7.1 | 72% / 7.2 | 84% / 7.6 | 89% / 7.7 | - | - | - | - | - |
| prod03_notrade_s0 | 66% / 6.7 | 73% / 7.1 | 84% / 7.5 | 87% / 7.6 | 90% / 7.7 | - | - | - | - | - |
| trade02_long_s0 | 16% / 4.4 | 59% / 6.6 | 74% / 7.1 | 70% / 7.0 | 80% / 7.5 | 85% / 7.6 | 88% / 7.7 | 90% / 7.7 | 90% / 7.7 | 95% / 7.9 |

## Learning curve vs 3 value bots (win rate / final VP)

| run | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline_s0 | 0% / 2.3 | 0% / 2.5 | - | - | - | - | - | - | - | - |
| baseline_s1 | 0% / 2.6 | 0% / 2.5 | - | - | - | - | - | - | - | - |
| baseline_s2 | 0.5% / 2.7 | 0% / 2.5 | - | - | - | - | - | - | - | - |
| bots_value_s0 | 0% / 2.3 | 0.2% / 2.9 | - | - | - | - | - | - | - | - |
| bots_vp_long_s0 | 0% / 2.2 | 0% / 2.5 | 0% / 2.6 | 0.5% / 2.8 | 1.0% / 2.9 | 1.0% / 2.8 | 2.5% / 3.0 | 1.0% / 3.1 | 2.5% / 3.2 | 0.5% / 3.2 |
| bots_vp_s0 | 0% / 2.5 | 0% / 2.8 | - | - | - | - | - | - | - | - |
| ctrl500_notrade_s0 | 0.5% / 2.7 | 0% / 2.8 | 2.0% / 3.1 | 3.5% / 3.4 | 2.8% / 3.6 | - | - | - | - | - |
| lmbda97_notrade_s0 | 0.5% / 2.7 | 0.5% / 2.8 | 2.0% / 3.0 | 1.5% / 3.2 | 4.2% / 3.5 | - | - | - | - | - |
| lrdecay_s0 | 0% / 2.4 | 0% / 2.7 | - | - | - | - | - | - | - | - |
| notrade_long_s0 | 0% / 2.6 | 2.5% / 2.9 | 2.5% / 3.0 | 1.0% / 3.2 | 0.5% / 3.4 | 3.0% / 3.2 | 2.0% / 3.4 | 3.0% / 3.5 | 6.5% / 3.9 | 5.5% / 3.8 |
| prod03_div03_lmbda99_notrade_s0 | 0% / 2.7 | 1.0% / 2.9 | 0.5% / 3.2 | 2.5% / 3.2 | 1.8% / 3.4 | - | - | - | - | - |
| prod03_div03_notrade_s0 | 1.0% / 2.8 | 1.0% / 2.9 | 1.5% / 3.3 | 3.0% / 3.2 | 2.8% / 3.4 | - | - | - | - | - |
| prod03_lmbda97_notrade_s0 | 1.0% / 2.8 | 1.0% / 3.0 | 4.0% / 3.2 | 4.0% / 3.4 | 2.8% / 3.6 | - | - | - | - | - |
| prod03_notrade_s0 | 0% / 2.7 | 1.0% / 3.1 | 1.5% / 3.1 | 1.5% / 3.2 | 3.5% / 3.6 | - | - | - | - | - |
| trade02_long_s0 | 0% / 2.3 | 0% / 2.6 | 0% / 2.6 | 0.5% / 2.7 | 0.5% / 2.8 | 0% / 2.8 | 0.5% / 2.9 | 0% / 3.1 | 3.5% / 3.2 | 3.8% / 3.4 |


## Added later on 2026-11-25 (same method, normal rules)

| run | iter | random | weighted | victory_point | value | VP vs value | types at setup | production | settle | city | road |
|---|---|---|---|---|---|---|---|---|---|---|---|
| prod03_div03_lmbda99_long_notrade_s0 | 999 | 94% | 82% | 83% | 3.3% | 3.59 ±0.15 | 3.54 | 0.53 | 0.55 | 0.84 | 4.50 |
| value_notrade_s0 | 499 | - | - | 89% | 3.5% | 3.58 ±0.15 | 3.51 | 0.54 | 0.52 | 0.89 | - |

Last five columns: against value bots. Robber, prod03_div03_lmbda99_long at 999 (from leader / by chance, of all):
370/386 of 952 vs victory_point, 195/220 of 619 vs value.

Learning curve of prod03_div03_lmbda99_long (win rate / final VP; 999 and 700 use 400 games, the rest 200):

| opponent | 500 | 700 | 800 | 900 | 999 |
|---|---|---|---|---|---|
| victory_point | 73% / 7.1 | 83% / 7.5 | 79% / 7.5 | 78% / 7.2 | 83% / 7.6 |
| value | 0.5% / 3.1 | 3.3% / 3.5 | 3.5% / 3.3 | 2.5% / 3.4 | 3.3% / 3.6 |

### P1 control: p1ctrl_prod03_div10_lmbda97_ownmove_notrade_s0

| iter | random | weighted | victory_point | value | VP vs value | types at setup | production | settle | city | road |
|---|---|---|---|---|---|---|---|---|---|---|
| 499 | 96% | 83% | 83% | 3.5% | 3.41 ±0.15 | 3.54 | 0.53 | 0.44 | 0.77 | 4.55 |

Last five columns: against value bots. Robber at 499 (from leader / by chance, of all): 415/417 of 1041 vs victory_point, 225/216 of 604 vs value.

| opponent | 100 | 200 | 300 | 400 | 500 |
|---|---|---|---|---|---|
| victory_point | 51% / 6.2 | 69% / 7.0 | 78% / 7.4 | 69% / 7.1 | 83% / 7.5 |
| value | 0.5% / 2.9 | 1.5% / 3.0 | 0% / 3.1 | 2.5% / 3.3 | 3.5% / 3.4 |

## Do agents trade for types they don't produce? (trade02_long_s0 @999, 2026-11-25)

200 games per setting. "Chance" = the share expected if the type received were picked at random from the 4 types
other than the one given. Margins treat trades as independent, so the real uncertainty is larger.

| setting | trade | n | received a type they don't produce (obs / chance) | received their weakest type | gave their strongest type |
|---|---|---|---|---|---|
| self-play, greedy | offers made | 15139 | 38% / 29% | 45% / 35% | 43% / 27% |
| self-play, greedy | completed, as offerer | 3723 | 35% / 28% | 43% / 34% | 44% / 27% |
| self-play, greedy | completed, as accepter | 3723 | 26% / 26% | 33% / 33% | 38% / 27% |
| self-play, greedy | bank / port | 4578 | 41% / 29% | 49% / 35% | 59% / 27% |
| self-play, sampled | completed, as offerer | 5925 | 30% / 26% | 40% / 34% | 40% / 27% |
| vs 3 victory_point | completed, as offerer | 2397 | 28% / 25% | 38% / 32% | 46% / 27% |
| vs 3 victory_point | bank / port | 1276 | 32% / 26% | 41% / 33% | 57% / 26% |

Offers and bank trades lean toward missing types (+7 to +12 points over chance); accepting is not selective.

## Added 2026-11-26: spot features, spot head, needs + trade-need reward, curriculum

Same method (400 games at final checkpoints, all four networks, seats rotating). Last six columns: against value bots.

| run | iter | random | weighted | victory_point | value | VP vs value | types at setup | production | settle | city | road |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cur1_value_notrade_long_s0 (notrade_long @999 + 1000 it vs 1 value bot) | 999 | 98% | 85% | 87% | **7.2%** | **4.28 ±0.16** | 3.63 | 0.53 | 0.77 | 1.40 | 3.89 |
| spothead_long_notrade_s0 (1000 it) | 999 | 99% | 95% | 91% | 3.0% | 3.70 ±0.15 | 3.57 | 0.54 | 0.56 | 0.92 | 5.20 |
| spothead_notrade_s0 | 499 | 96% | 89% | 90% | 3.0% | 3.40 ±0.14 | 3.53 | 0.54 | 0.43 | 0.81 | 5.44 |
| spot_notrade_s0 | 499 | 96% | 84% | 85% | 2.8% | 3.37 ±0.15 | 3.48 | 0.53 | 0.46 | 0.71 | 5.06 |
| p1_spot_prod03_div10_lmbda97_ownmove_notrade_s0 | 499 | 90% | 75% | 74% | 1.3% | 3.23 ±0.13 | 3.58 | 0.52 | 0.33 | 0.69 | 5.11 |
| cur1_value_spothead_long_s0 (spothead_long @999 + 1000 it vs 1 value bot) | 999 | 92% | 78% | 78% | 4.5% | 3.81 ±0.16 | 3.59 | 0.53 | 0.56 | 1.02 | 4.53 |
| cur2_value2_notrade_long_s0 (cur1 @999 + 1000 it vs 2 value bots) | 999 | 94% | 82% | 82% | 4.5% | 4.07 ±0.14 | 3.61 | 0.53 | 0.56 | 1.35 | 3.31 |
| need_tradeneed05_trade02_s0 (trading, offers on) | 999 | 100% | 97% | 98% | 3.0% | 3.46 ±0.14 | 3.48 | 0.54 | 0.40 | 0.83 | 5.43 |
| need_tradeneed05_trade02_s0 (offers off) | 999 | 98% | 90% | 88% | 3.5% | 3.45 ±0.14 | 3.48 | 0.54 | 0.38 | 0.84 | 5.47 |

For comparison: notrade_long 93% / 5.5% / 3.81; ctrl500 90% / 2.8% / 3.60; trade02_long 95% / 3.8% / 3.35 (offers off 85% / 4.0% / 3.39).
cur1_value_spothead_long_s0: curriculum on the spot-head agent gained only +0.11 VP (3.70 -> 3.81) vs value, against +0.47 for the plain agent (3.81 -> 4.28), and fell to 78% vs victory_point (from 91%). Spot head + curriculum is worse than plain cur1. Robber: steals from the leader well above chance vs weak bots (victory_point 529 of 1100 vs 455; weighted 504 vs 457; random 482 vs 447) but below vs value (205 of 640 vs 234).
cur1_value_notrade_lr1e4_s0 (cur1 @999 + 500 it vs 1 value bot at lr 1e-4): 4.30 ±0.16 VP / 6.0% vs value, 90% vs victory_point, 3.56 types, 1.39 cities = same as cur1 (4.28 / 7.2% / 87%). Lower lr neither hurts nor helps: cur1 looks converged. Robber vs value: 279 leader steals of 666 vs 240 by chance; vs victory_point 292 of 762 vs 306.
spothead_long (1000 it) matches its control notrade_long (3.70 vs 3.81 VP, 3.0% vs 5.5% vs value; 91% vs 93% vs victory_point): no gain from the spot head at 1000 it. Its robber steals from the leader above chance vs victory_point bots (368 vs 320 expected of 793) but not vs value (180 vs 208 of 582).
cur2 (2 value bots) did not beat cur1: 4.07 vs 4.28 VP and 4.5% vs 7.2% against value bots (within noise on VP), and lower against victory_point (82% vs 87%).
Robber: no run steals from the leader more than chance (cur1 vs value 241 vs 237 of 655).

Learning curves (win rate / final VP; 200 games, 400 at the last point):

| run | opponent | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cur1_value_notrade_long | value | 1.5% / 3.30 | 2.5% / 3.25 | 1.5% / 3.19 | 2.0% / 3.27 | 2.0% / 3.37 | 3.0% / 3.63 | 2.5% / 3.42 | 2.0% / 3.55 | 3.5% / 3.78 | 7.2% / 4.28 |
| cur1_value_notrade_long | victory_point | 68% / 7.0 | 69% / 6.9 | 68% / 7.1 | 72% / 7.2 | 78% / 7.2 | 65% / 6.9 | 79% / 7.4 | 75% / 7.4 | 84% / 7.6 | 87% / 7.6 |
| cur2_value2_notrade_long | value | 0.0% / 3.09 | 2.0% / 3.04 | 1.5% / 3.24 | 0.0% / 2.98 | 0.5% / 3.19 | 2.0% / 3.31 | 3.5% / 3.60 | 0.5% / 3.39 | 7.0% / 3.88 | 4.5% / 4.07 |
| spothead_long_notrade | value | 0.5% / 2.77 | 0.5% / 2.89 | 1.0% / 3.06 | 1.0% / 3.04 | 2.5% / 3.10 | 4.5% / 3.40 | 2.5% / 3.35 | 3.5% / 3.49 | 5.0% / 3.71 | 3.0% / 3.70 |
| spothead_long_notrade | victory_point | 48% / 6.2 | 62% / 6.9 | 77% / 7.2 | 78% / 7.3 | 80% / 7.4 | 84% / 7.6 | 86% / 7.6 | 84% / 7.5 | 90% / 7.7 | 91% / 7.7 |
| spothead_notrade | value | 0.5% / 2.73 | 0.5% / 2.91 | 1.0% / 2.98 | 2.5% / 3.15 | 3.0% / 3.40 | | | | | |
| spothead_notrade | victory_point | 51% / 6.3 | 71% / 7.1 | 82% / 7.5 | 86% / 7.6 | 90% / 7.7 | | | | | |
| spot_notrade | value | 0.5% / 2.60 | 0.5% / 2.79 | 3.0% / 3.04 | 1.5% / 3.19 | 2.8% / 3.37 | | | | | |
| spot_notrade | victory_point | 49% / 6.0 | 65% / 6.9 | 81% / 7.3 | 79% / 7.4 | 85% / 7.6 | | | | | |
| need_tradeneed05_trade02 | value | 0% / 2.19 | 0% / 2.23 | 0% / 2.29 | 0% / 2.69 | 1.5% / 2.83 | 0.5% / 2.92 | 0% / 3.05 | 2.0% / 3.21 | 1.0% / 3.20 | 3.0% / 3.46 |
| need_tradeneed05_trade02 | victory_point | 11% / 3.8 | 24% / 4.4 | 52% / 6.3 | 76% / 7.3 | 89% / 7.7 | 89% / 7.7 | 96% / 7.8 | 96% / 8.0 | 96% / 7.9 | 98% / 8.0 |

Trade choices, need_tradeneed05_trade02 @999 vs trade02_long @999 (got a type the trader doesn't produce, observed / chance):

| setting | trade02_long | need_tradeneed05_trade02 |
|---|---|---|
| self-play greedy, completed as offerer | 35% / 28% | 39% / 26% |
| self-play greedy, bank / port | 41% / 29% | 44% / 28% |
| self-play greedy, accepted | 26% / 26% | 29% / 26% |
| vs victory_point, completed as offerer | 28% / 25% | 34% / 25% |
| vs victory_point, bank / port | 32% / 26% | 39% / 26% |

## Head-to-head trading: need_tradeneed05_trade02 (A) vs trade02_long (B), both @999 (2026-11-26)

2 seats each, all 6 seat layouts equally often. Equal strength = 50% of wins.

| moves | games | A share of wins | VP A / B | A per player per game: missing-type cards / hand utility from trades | B: same |
|---|---|---|---|---|---|
| greedy (as in all evaluations) | 600 | 44% ±4 | 5.16 / 5.43 | +5.4 / +0.71 | +4.3 / +0.96 |
| sampled (as in training) | 300 | 56% ±6 | 5.33 / 4.99 | +6.1 / +0.79 | +5.1 / +0.78 |

Greedy: B offers A 9.3 trades per game and A accepts; B gains +0.16 hand utility per trade, A +0.004. A collects more
missing-type cards (what its reward pays for) but less immediate building value. No clear winner overall (48% of 900).

## 3 learners (same run) vs 1 value bot, as in curriculum training (2026-11-26)

400 games each, the bot's seat rotates. If all four were equal, the bot would win 25%. Lower = learners do better.

| run | offers | value bot wins | bot VP | learner VP | trades per game |
|---|---|---|---|---|---|
| need_tradeneed05_trade02_s0 | on | **47.8% ±4.9** | 6.37 | 4.76 | 13.5 |
| need_tradeneed05_trade02_s0 | off | 69.0% ±4.5 | 7.14 | 4.14 | 0 |
| trade02_long_s0 | on | 60.0% ±4.8 | 6.97 | 4.47 | 7.9 |
| trade02_long_s0 | off | 72.5% ±4.4 | 7.29 | 4.04 | 0 |
| notrade_long_s0 (never trades) | - | 58.5% ±4.8 | 6.76 | 4.53 | 0 |
| cur1_value_notrade_long_s0 (never trades) | - | 57.2% ±4.8 | 6.73 | 4.79 | 0 |

Trading among the learners cuts the bot's wins by 21 points (new trading setup) and 12 points (trade02_long). With
offers on, the new trading agents beat the bot more often than either no-trading agent. "Offers off" handicaps agents
trained to trade, so the fair comparison is against the no-trading runs.

## Imitation of value bots (2026-11-27)

imitation_value_notrade_s0: train_imitation_learning.py --rounds 60 --no-trading (plain reward, no extra features), no PPO yet.
Final 77.5% move agreement with the value bot.

| checkpoint | games | win vs value | VP vs value | types at setup | cities |
|---|---|---|---|---|---|
| round 10 | 200 | 5.0% | 3.96 ±0.23 | 3.67 | 0.79 |
| round 20 | 200 | 10.0% | 4.32 ±0.25 | 3.77 | 0.91 |
| round 30 | 200 | 10.0% | 4.47 ±0.25 | 3.63 | 0.89 |
| round 40 | 200 | 7.5% | 4.33 ±0.24 | 3.67 | 0.86 |
| round 50 | 200 | 9.0% | 4.51 ±0.25 | 3.69 | 0.96 |
| **round 60** | 400 | **11.0%** | **4.66 ±0.18** | 3.74 | 1.02 |

Round 60 also: 91% vs victory_point (types 3.95), 95% vs weighted. Best result so far against value bots, ahead of
cur1 (4.28 / 7.2%) after 2000 PPO iterations. Placement improved only slightly (3.74 vs 3.63 types; bots 4.7).
Robber: steals from the leader below chance (value 229 of 689 vs 249; victory_point 232 of 741 vs 296).

### PPO after imitation: imit_ppo_notrade_long_s0 (resume imitation @59, 1000 it vs victory_point bots, lr 1e-4)

| iter | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 999 |
|---|---|---|---|---|---|---|---|---|---|---|
| win / VP vs value | 1.0% / 3.07 | 1.0% / 3.08 | 2.0% / 3.30 | 2.5% / 3.10 | 1.0% / 3.06 | 3.0% / 3.25 | 2.5% / 3.50 | 7.0% / 3.94 | 8.0% / 4.07 | 9.5% / 4.30 ±0.18 |
| types at setup | 3.54 | 3.42 | 3.45 | 3.46 | 3.42 | 3.47 | 3.50 | 3.43 | 3.54 | 3.60 |

Final also: 90% vs victory_point, 93% vs weighted. PPO wiped most of the imitation gain within 100 iterations
(4.66 -> 3.07 VP vs value, even at lr 1e-4) and only climbed back to 4.30, below imitation alone and level with cur1.
Training against victory_point bots pulls the agent away from value-bot play.

### Trading curriculum, 3 learners vs 1 value bot (2026-11-27)

Same method as above (script rewritten after a reboot; the starting checkpoint reproduces: 48.0% / 69.5% vs 47.8% / 69.0%).

| run | offers | value bot wins | bot VP | learner VP | trades per game |
|---|---|---|---|---|---|
| cur1_value_need_tradeneed05_trade02_s0 (start + 1000 it vs 1 value bot) | on | **43.8% ±4.9** | 6.24 | 4.99 | 18.6 |
| cur1_value_need_tradeneed05_trade02_s0 | off | 69.3% ±4.5 | 7.15 | 4.13 | 0 |
| need_tradeneed05_trade02_s0 (start) | on | 48.0% ±4.9 | 6.41 | 4.78 | 13.7 |
| need_tradeneed05_trade02_s0 (start) | off | 69.5% ±4.5 | 7.17 | 4.09 | 0 |

The curriculum made the learners trade more (13.7 -> 18.6 trades per game) and cut the bot's wins by 4 points, within the margin.
Without offers nothing changed, so the gain (if real) is in trading, not in the rest of the game.

### Trading curriculum trade02 and early curriculum-from-imitation checkpoints (2026-11-27)

3 learners vs 1 value bot, 400 games:

| run | offers | value bot wins | bot VP | learner VP | trades per game |
|---|---|---|---|---|---|
| cur1_value_trade02_long_s0 (trade02_long + 1000 it vs 1 value bot) | on | 63.8% ±4.7 | 6.98 | 4.59 | 15.8 |
| cur1_value_trade02_long_s0 | off | 83.5% ±3.6 | 7.57 | 3.89 | 0 |
| trade02_long_s0 (start, 2026-11-26) | on / off | 60.0% / 72.5% | | 4.47 / 4.04 | 7.9 |

The trade02 curriculum made the learners worse, most clearly without offers (bot 72.5% -> 83.5%): they lean on trading more.

Curriculum vs 1 value bot at lr 1e-4, early checkpoints vs 3 value bots (200 games):

| run (start VP) | 100 | 200 | 300 |
|---|---|---|---|
| cur1_value_imit_long_s0 (from PPO, 4.30) | 2.0% / 3.36 | 2.5% / 3.44 | 3.5% / 3.77 |
| cur1_value_imit_noppo_s0 (from imitation, 4.66) | 0.0% / 2.86 | 1.0% / 3.21 | 0.5% / 3.10 |

Skipping PPO did not avoid the collapse: any PPO from the imitated policy drops it ~1.5-1.8 VP within 100 iterations,
whatever the opponent. Suspects: entropy bonus (0.01) flattening the sharp imitated policy, and a critic that does not
fit PPO's own play (critic loss rose late in imitation).

## PPO from imitation with critic warm-up, no entropy, KL penalty (2026-11-27)

All resume from `imitation_value_notrade_s0/iter_0059.pt` (4.66 VP / 11.0% vs value). `--bots value --no-trading --lr 1e-4 --critic-warmup 50 --entropy 0`. Vs value: 400 games at the final, 200 earlier (±0.25 VP).

| Run | 100 | 200 | 300 | 400 | final vs value | final vs victory_point |
|---|---|---|---|---|---|---|
| bc02 (`--bc-weight 0.2`) | 4.66 / 11.0% | 4.55 / 7.0% | 4.58 / 10.5% | 4.55 / 7.5% | **4.67 / 11.7%** | 91.5% |
| no penalty | 3.97 / 6.5% | | | | 4.40 / 10.7% | 89.0% |
| bc02 + `--bc-decay 0.995` | 4.67 / 11.5% | 4.42 / 6.0% | 4.65 / 12.5% | 4.68 / 11.5% | **4.80 / 14.5%** | 92.0% |
| cur1_value_imit_long (from imit→PPO vs VP, 1000 it) | 3.36 | 3.44 | 3.77 | | 4.37 / 9.2% | 89.5% |
| cur1_value_imit_noppo (from imitation, 1000 it) | 2.86 | 3.21 | 3.10 | | 3.94 / 4.8% | 84.8% |

The KL penalty preserves the imitation policy but PPO doesn't improve on it; everything else ends below imitation.

## Training longer (2026-11-28)

Vs value bots, 200 games (±0.25 VP) unless noted.

| Run | 200 | 400 | 500 | 600 | 800 | 1000 | 1500 | final |
|---|---|---|---|---|---|---|---|---|
| cur1_value_imit_long_ext_s0 (+1000 it from cur1_value_imit_long @999 = 4.37) | 3.42 / 0.5% | 3.90 / 4.5% | | 3.94 / 6.0% | 4.18 / 5.5% | | | 4.36 / 10.2% (400 g), 90.0% vs victory_point |
| imit_warm50_ent0_bc02_decay9988_long_s0 (2000 it, running) | | | 4.71 / 12.5% | | | 4.71 / 9.5% | 4.67 / 14.0% | |

The extension dipped after the learning-rate restart and climbed back to the same 4.36: no gain from 1000 more iterations.
The 2000-iteration decayed-penalty run stays at imitation level (4.67-4.71); the 500-iteration version ended at 4.80.

Imitation 300 rounds (imitation_value_notrade_long_s0, 400 g each): 4.38 @19, 4.30 @99, 4.50 @199, 4.43 @259, 4.39 @279, 4.61 / 11.5% @299 — same as 60 rounds (4.66). Plateau.

Imitation with more data per round (imitation_value_notrade_keep15_s0, 60 rounds, `--keep 15` instead of 5): round 29 4.41 / 11.5% (200 g), round 59 4.53 / 11.5% (400 g), 92.0% vs victory_point, 76.2% move agreement. Not better than `--keep 5` (4.66): the data window isn't what limits imitation.
