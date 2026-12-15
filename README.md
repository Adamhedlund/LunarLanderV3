# Lunar Lander med DQN

En reinforcement learning-agent som lär sig landa i Gymnasiums `LunarLander-v3`. Agenten använder **DQN** (Deep Q-Network), skriven från grunden i PyTorch, utan Stable-Baselines eller liknande bibliotek.

**Det du ska titta på:** den här README:n (alla resultat och grafer) och koden i [`dqn.py`](dqn.py).

## Resultat

Mätt på **100 landningar som agenten aldrig sett under träningen** (seeds 1000–1099), utan slumpmässiga knapptryck.

| Agent | Snittpoäng | Lyckade landningar (≥ 200) |
|---|---|---|
| Slumpagent (otränad, trycker på måfå) | −192 | 0 / 100 |
| Körning 1: 600 episoder (slutmodellen) | 14 | 10 / 100 |
| Körning 2: 1500 episoder, **före** (utan target-nätverk, bästa checkpoint) | 248 | 93 / 100 |
| **Körning 3: 1500 episoder, efter (med target-nätverk, bästa checkpoint)** | **263** | **99 / 100** |

![Utvärdering](assets/eval_bars.png)

**Success-kriterium:** snitt ≥ 200 poäng över 100 osedda landningar. Enligt Gymnasiums dokumentation (och det som står om uppgiften på nätet) räknas Lunar Lander som "löst" vid 200 poäng, så det är det jag har siktat på. Körning 2 och 3 klarar det. **Modellen jag lämnar in är `models/dqn_target_best.pt` (körning 3).**

Så här fördelar sig poängen på de 100 landningarna. En bra agent har nästan alla landningar till höger om 200-strecket:

![Poängfördelning](assets/score_hist.png)

## Vad jag gjorde

Jag tränade DQN tre gånger. Körning 1 och 2 har samma inställningar men olika längd. Körning 3 är körning 2 med **ett target-nätverk** tillagt (se nedan) och inget annat ändrat:

![Träningskurvor](assets/training_curve.png)

- **Körning 1 (600 episoder).** Träningskurvan nådde nästan 200, men när jag lät slutmodellen spela utan slump klarade den bara 10 av 100 landningar. När jag mätte den på seeds 0–99 tog 93 av 100 spel slut på tid (1000 steg): agenten **svävade kvar i luften**. Den hade lärt sig att inte krascha, men inte att landa.
- **Körning 2 (1500 episoder).** Jag sparade en checkpoint var 50:e episod och dessutom modellen med högst snitt över 100 episoder. Sedan mätte jag flera av dem på nya landningar och valde en.

- **Körning 3 (1500 episoder, med target-nätverk).** Jag lade till ett target-nätverk för att få träningen stabilare, eftersom jag hade sett att poängen svängde mycket mellan checkpoints. Resultatet blev bättre och jämnare, se nästa avsnitt.

## Före och efter: target-nätverk

Det enda som skiljer körning 2 (före) och körning 3 (efter) är att facit i `learn` räknas med en **frusen kopia** av nätverket (`target_net`) som uppdateras var 1000:e steg, i stället för med samma nätverk som tränas. Inställningarna är annars identiska.

| | Före (körning 2) | Efter (körning 3) |
|---|---|---|
| Snitt, 100 osedda landningar | 248 | **263** |
| Lyckade landningar (≥ 200) | 93 / 100 | **99 / 100** |
| Träningssnitt sista 100 episoder | 243 | 257 |
| Episod där träningssnittet först nådde 200 | 1353 | **708** |

För att se stabiliteten mätte jag checkpoints från episod 1000 till 1500 (var 50:e) på 100 landningar var (seeds 0–99, utan slump):

![Före och efter](assets/checkpoints.png)

- **Före:** poängen hoppar mycket. Till exempel 244 vid episod 1300, 17 vid 1350 och 237 vid 1400. Bara 3 av 11 checkpoints har snitt över 200.
- **Efter:** 10 av 11 checkpoints har snitt över 200. Enda tydliga dippen är episod 1050 (132).

**Viktigt att veta:** varje version är tränad **en gång**. Jag såg tidigare att samma inställningar kan ge olika resultat från körning till körning, så en del av skillnaden kan vara slump. Att nästan alla checkpoints blev bra talar ändå för att target-nätverket gjorde träningen stabilare. Jag har inte upprepat körningarna för att bevisa det.

Det jag lärde mig:

1. **Träningspoängen räcker inte.** Under träning gör agenten fortfarande slumpmässiga knapptryck, och poängen ser bättre ut än vad agenten klarar på egen hand. Därför mäter jag alltid på nya starter i `evaluate.py`.
2. **DQN är inte jämnt bättre över tid.** När jag mätte några checkpoints från körning 2 på seeds 0–99 hade `ep1300` snitt 244, men `ep1350` bara 17 (92 av 100 spel tog slut på tid). Hade jag lämnat in en slumpvis checkpoint kunde det ha blivit en dålig. Det är därför man sparar ofta och väljer efter mätning.
3. **Slumpen spelar stor roll.** Körningarna har samma inställningar men kurvorna skiljer sig redan före episod 600.

## Hur DQN fungerar här (kort)

- **Nätverk:** tar de 8 siffrorna som beskriver läget (position, fart, lutning, benkontakt) och ger ett **Q-värde** för var och en av de 4 knapparna (8 → 64 → 64 → 4, ReLU mellan lagren). Agenten trycker på knappen med högst Q-värde.
- **Replay-minne:** varje steg `(state, action, reward, next_state, done)` sparas (max 100 000). Nätverket tränas på 64 slumpade minnen åt gången, eftersom steg som följer på varandra är nästan likadana.
- **Facit (Bellman):** `reward + 0,99 × bästa Q-värdet i nästa läge`, och bara `reward` om spelet tog slut. Nätverket justeras med Adam så att dess gissning närmar sig facit (Huber-loss).
- **Epsilon-greedy:** agenten börjar med 100 % slumpmässiga knapptryck och minskar till 1 % (×0,995 per episod), så att den först utforskar och sedan litar på det den lärt sig.
- **Target-nätverk:** facit (`next_q`) räknas med `target_net`, en kopia av nätverket som kopieras om från det tränade nätverket var 1000:e steg (`TARGET_UPDATE`). Då flyttar sig inte facit hela tiden medan nätverket tränas. Körning 1 och 2 gjordes **utan** detta, körning 3 med (som i originalartikeln).
- Jag tränar var 4:e steg.

Inställningar: `GAMMA = 0.99`, `LR = 5e-4`, `BATCH_SIZE = 64`, `EPS_DECAY = 0.995` och 64 neuroner per dolt lager.

## Filer

| Fil | Innehåll |
|---|---|
| [`dqn.py`](dqn.py) | Nätverk, replay-minne, `act`, `learn` och träningsloopen. Sparar CSV, checkpoints och bästa modellen. Innehåller target-nätverket (körning 3) |
| [`evaluate.py`](evaluate.py) | Mäter en modell på 100 landningar utan slump |
| [`baseline.py`](baseline.py) | Mäter slumpagenten på samma landningar |
| [`checkpoints.py`](checkpoints.py) | Mäter checkpoints från körning 2 och 3 (för före/efter-grafen) |
| `logs/*.csv` | Poäng per episod från träning och utvärdering |
| `assets/*.png` | Graferna i den här README:n |

Modellerna (`models/`) ligger inte i repot. De lämnas in via itslearning.

## Köra själv

Kräver [uv](https://docs.astral.sh/uv/).

```bash
uv sync                           # skapar .venv med alla beroenden
uv run python dqn.py           # träna (ändra RUN_NAME och N_EPISODES överst i filen)
uv run python evaluate.py      # mäta en modell (ändra MODEL_NAME överst)
uv run python baseline.py      # mäta slumpagenten
uv run python checkpoints.py   # mäta checkpoints för före/efter-grafen
```

**Om du vill återskapa "före":** körning 1 och 2 gjordes med en tidigare version av `dqn.py` utan `target_net`. Koden i repot är den nya versionen. För att köra "före" tar man bort `target_net` i `train()` och låter `learn` räkna `next_q` med `q_net` igen. Resultaten från körning 1 och 2 finns kvar i `logs/`.

Körning 3 har `RUN_NAME = "target"`, körning 2 hade `"ep1500"`. Träningen sparar `models/dqn_<RUN_NAME>_ep<N>.pt` var 50:e episod, `..._best.pt` (högst snitt över 100 episoder) och `logs/dqn_<RUN_NAME>_train.csv`. 1500 episoder tar cirka 7–10 minuter på en vanlig CPU.

## Användning av AI

Jag har använt **Claude (Anthropic) via Claude Code** som handledare.

- **`dqn.py` och `evaluate.py` har jag skrivit själv**, steg för steg, medan Claude förklarade begreppen, gav ledtrådar och hjälpte mig felsöka. Claude gjorde några enstaka ändringar direkt i filerna på min begäran: flyttade checkpoint-sparandet i `train()` till rätt plats och lade till `MODEL_NAME`, `SEEDS` och CSV-sparandet i `evaluate.py`. Target-nätverket i `dqn.py` (körning 3) skrev jag också själv, steg för steg med Claude som handledare.
- **`baseline.py`, `checkpoints.py`, graferna och den här README:n skrevs av Claude** utifrån mina resultat och instruktioner.
- Algoritmen följer Mnih et al. (2015), *Human-level control through deep reinforcement learning*, i förenklad form (se ovan). Ingen kod är kopierad från andra repon.
