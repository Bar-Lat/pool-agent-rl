# Wykorzystanie uczenia się ze wzmocnieniem w uproszczonej symulacji gry w bilard

Projekt realizowany wykonany w ramach przedmiotu *Uczenie się ze Wzmocnieniem*.

## Struktura projektu

- `src/physics.py` &mdash; odpowiada za symulację fizyki gry w bilard 2D. Znajdują się w nim klasy `BilliardPhysics`, `Ball` oraz `ShotResult`.
- `src/env.py` &mdash; zawiera środowisko `BilliardEnv`, przygotowane zgodnie z interfejsem biblioteki Gymnasium.
- `src/agents/` &mdash; katalog z agentami bazowymi: `RandomAgent` oraz `GreedyAgent`.
- `src/evaluate.py` &mdash; służy do testowania agentów bazowych oraz wytrenowanego modelu PPO, jeśli jest dostępny. Wyniki agentów bazowych zapisywane są w pliku `results/baseline_results.json`.
- `src/train.py` &mdash; skrypt odpowiedzialny za trening agenta PPO z wykorzystaniem biblioteki `stable-baselines3`.
- `src/plot_results.py` &mdash; generuje wykres krzywej uczenia na podstawie logów zapisanych przez `Monitor`.
- `tests/test_env.py` &mdash; zawiera testy sprawdzające poprawność działania środowiska, obsługę przypadków brzegowych oraz powtarzalność wyników dla tego samego `seed`.
- `requirements.txt` &mdash; zawiera listę bibliotek wymaganych do uruchomienia projektu.
- `report/` &mdash; katalog z raportem projektowym przygotowanym w LaTeX (`main.tex`).

## Wymagania i instalacja

Aby uruchomić projekt, należy w pierwszej kolejności pobrać repozytorium i zainstalować wymagane biblioteki. Można to zrobić za pomocą poniższych poleceń:

```bash
git clone https://github.com/Bar-Lat/pool-agent-rl.git
cd pool-agent-rl
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Uruchomienie

### 1. Testy środowiska

Testy pozwalają sprawdzić zgodność środowiska z Gymnasium, poprawność obsługi różnych sytuacji oraz powtarzalność wyników przy użyciu tego samego ziarna.

```bash
python -m unittest tests/test_env.py
```

### 2. Ewaluacja agentów

Uruchomienie poniższego polecenia pozwala przetestować agentów Random i Greedy:

```bash
python -m src.evaluate
```

Wyniki zostaną wyświetlone w konsoli i zapisane w pliku `results/baseline_results.json`. Jeżeli w katalogu `results/models/` znajduje się wcześniej wytrenowany model `ppo_billiard.zip`, skrypt automatycznie przeprowadzi również jego ewaluację.

### 3. Trening agenta PPO i generowanie wykresu

Trening agenta PPO oraz wygenerowanie wykresu przedstawiającego przebieg uczenia można wykonać za pomocą następujących poleceń:

```bash
python -m src.train
python -m src.plot_results
```