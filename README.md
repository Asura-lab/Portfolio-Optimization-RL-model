# Portfolio Optimization with Reinforcement Learning

Reinforcement Learning ашиглан хувьцааны портфолио динамикаар удирдах систем. Уламжлалт Markowitz болон Buy-and-Hold стратегиас өндөр Sharpe Ratio, бага Maximum Drawdown-тай байхыг зорино.

## Тойм

Уламжлалт портфолио оновчлол нь статик орчинд тооцоолдог бөгөөд зах зээлийн динамик өөрчлөлтийг бодит цагт дасан зохицох чадвар муутай. Энэ төсөл нь RL агентыг Gym орчинд сургаж, хөрөнгийн жинг өдөр бүр тохируулан, урт хугацааны нийт өгөөжийг нэмэгдүүлдэг.

**Зорилтот үзүүлэлтүүд**

| Үзүүлэлт | Зорилт |
|----------|--------|
| Sharpe Ratio | > 1.0 |
| Maximum Drawdown | < 20% |
| Calmar Ratio | > 0.5 |
| Alpha (vs S&P 500) | > 3% жилд |

## Архитектур

```
Зах зээлийн өгөгдөл (yfinance)
        |
        v
  Data Pipeline
  (цэвэрлэгээ, feature engineering)
        |
        v
  Portfolio Gym Environment
  (state, action, reward)
        |
        v
  RL Agent (PPO → SAC)
  (Actor-Critic нейрон сүлжээ)
        |
        v
  Backtesting & Evaluation
  (Sharpe, Drawdown, Alpha)
        |
        v
  FastAPI Inference Server
  (өдрийн арилжааны шийдвэр)
```

## MDP Тодорхойлолт

- **State:** T=60 өдрийн market features (RSI, MACD, Bollinger г.м.) + одоогийн портфолийн жин
- **Action:** N хөрөнгө + cash-ийн жин (Softmax нормализацитай тасралтгүй орон зай)
- **Reward:** `alpha * log_return - beta * transaction_cost - gamma * drawdown`
- **Episode:** 252 арилжааны өдөр (1 жил)

## Алгоритм

| Үе шат | Алгоритм | Зорилго |
|--------|---------|---------|
| 1 | PPO | Baseline, тогтвортой сургалт |
| 2 | SAC | Харьцуулалт, sample efficiency |

## Технологийн стек

- **Python 3.11**
- **PyTorch 2.x** — нейрон сүлжээ
- **Stable-Baselines3** — PPO, SAC алгоритм
- **Gymnasium** — орчны интерфейс
- **yfinance / pandas-ta** — зах зээлийн өгөгдөл, техник үзүүлэлт
- **MLflow** — туршилт хянах
- **Optuna** — hyperparameter хайлт
- **FastAPI** — inference server
- **Plotly / Dash** — үр дүнг харуулах

## Хавтасны бүтэц

```
Portfolio_Optimization/
├── data/
│   ├── raw/            - татаж авсан цул өгөгдөл
│   ├── processed/      - цэвэрлэгдсэн өгөгдөл
│   ├── features/       - feature engineering хийгдсэн
│   └── splits/         - train/val/test хуваалт
├── envs/
│   └── portfolio_env.py
├── models/
│   ├── agent.py
│   └── checkpoints/
├── training/
│   ├── train.py
│   └── hyperparams/
├── evaluation/
│   ├── backtest.py
│   └── metrics.py
├── deployment/
│   ├── inference.py
│   └── scheduler.py
├── notebooks/
├── tests/
├── configs/
└── requirements.txt
```

## Суулгах

```bash
git clone https://github.com/Asura-lab/Portfolio-Optimization-RL-model.git
cd Portfolio-Optimization-RL-model

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt

cp .env.example .env
# .env файлд API key-г бөглөнө
```

## Ашиглах

**Өгөгдөл татах**
```bash
python data/download.py --tickers AAPL MSFT GOOGL --start 2010-01-01
```

**Загвар сургах**
```bash
python training/train.py --algo ppo --timesteps 2000000
```

**Backtesting**
```bash
python evaluation/backtest.py --model models/checkpoints/best_model
```

**MLflow dashboard**
```bash
mlflow ui
```

## Өгөгдлийн хуваалт

| Хэсэг | Хугацаа | Зориулалт |
|-------|---------|----------|
| Train | 2010–2018 | Сургалт |
| Validation | 2019–2020 | Hyperparameter tuning |
| Test | 2021–2024 | Эцсийн үнэлгээ |

Data leakage-аас сэргийлэн rolling window-ийн тооцоолол зөвхөн өнгөрсөн өгөгдлийг ашиглана.

## Benchmark Харьцуулалт

- Buy and Hold
- Equal Weight Rebalancing
- Markowitz Mean-Variance
- S&P 500 (SPY ETF)

## Хувь нэмэр оруулах

1. Fork хийнэ
2. Feature branch үүсгэнэ (`git checkout -b feature/нэмэлт`)
3. Commit хийнэ (Монголоор)
4. Pull request нээнэ

## Лиценз

MIT License

---

Баримт бичиг: [Obsidian Vault](https://github.com/Asura-lab/Portfolio-Optimization-RL-model) дотор `docs/` хавтасд байна.
