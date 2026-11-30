Cristian Aquino - DS340W, Fall 2026

This project is a reproduction and extension of un-xPass for DS 340W. The code is based on ML-KULeuven/un-xPass by Robberechts, Van Roy & Davis (KDD 2023). This project uses the Euro 2020 and 2024 datasets for training and testing, while using the World Cup 2022 data as the unseen set, split by match not by pass. I made this change because the paper used 2020/21 and 2021/22 Premier League data, which requires a paid StatsBomb subscription. Original code is Apache 2.0, see LICENSE.rst.

Environment: Python 3.10 (3.13 breaks torch 1.13.1), multimethod < 2.0 and
click < 8.2 pinned or the CLI crashes.

## Setup and run

Windows: 

    git clone https://github.com/CristianAquino22/ds340w-project.git
    cd ds340w-project
    py -3.10 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    pip install --no-deps -e .
    python -W ignore::FutureWarning run.py benchmark --dataset euros_test

macOS:

    git clone https://github.com/CristianAquino22/ds340w-project.git
    cd ds340w-project
    python3.10 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pip install --no-deps -e .
    python -W ignore::FutureWarning run.py benchmark --dataset euros_test

If `python3.10 --version` fails, install 3.10 from python.org first.

## What you should see

The trained models and the Euro test set are committed to the repo
(`stores/models` and `stores/datasets/euros_test`), so the benchmark runs straight
after install. Nothing is downloaded and nothing is retrained. The line that
matters is:

    SoccerMap (pass selection)   0.440   0.513

0.440 is my pass selection accuracy on the Euro test set, 0.513 is the parent
paper's.

The other results in the paper (World Cup transfer, the spatial ablation, the game
state analysis) use datasets that are too large to commit. They are rebuilt with
`run.py download`, `features`, `pool` and `datasets`.

## The paper
The full paper is in this repo as 'ds340w-paper.pdf' (methodology, results, limitations, etc.)
