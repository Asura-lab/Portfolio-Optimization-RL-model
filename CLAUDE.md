# Portfolio Optimization RL - Claude Context

## Зорилго

Reinforcement Learning ашиглан хувьцааны портфолио динамикаар удирдах систем бүтээх.
Уламжлалт Markowitz болон Buy-and-Hold стратегиас өндөр Sharpe Ratio, бага Drawdown-тай байхыг зорино.

## Баримт Бичгүүд (Obsidian Vault)

Дэлгэрэнгүй баримт бичгүүд энд байна:
`C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\`

| Файл | Агуулга |
|------|---------|
| [00-overview.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\00-overview.md) | Ерөнхий тойм, үе шатууд |
| [01-problem-formulation.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\01-problem-formulation.md) | MDP тодорхойлолт |
| [02-data-pipeline.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\02-data-pipeline.md) | Өгөгдлийн урсгал |
| [03-environment-design.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\03-environment-design.md) | Gym орчны загвар |
| [04-model-architecture.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\04-model-architecture.md) | Нейрон сүлжээний бүтэц |
| [05-training-strategy.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\05-training-strategy.md) | Сургалтын стратеги |
| [06-evaluation-framework.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\06-evaluation-framework.md) | Үнэлгээний тогтолцоо |
| [07-deployment.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\07-deployment.md) | Байршуулалт |
| [decisions/2026-05-14-rl-algorithm-choice.md](C:\Users\Acer\Documents\Obsidian Vault\01-Projects\Portfolio_Optimization\decisions\2026-05-14-rl-algorithm-choice.md) | RL алгоритм сонголтын шийдвэр |

## Хөгжүүлэлтийн хавтас

Кодын үндсэн хавтас: `C:\Users\Acer\Desktop\RL\Portfolio_Optimization`

```
Portfolio_Optimization/
├── data/
│   ├── raw/               - татаж авсан цул өгөгдөл
│   ├── processed/         - цэвэрлэгдсэн өгөгдөл
│   ├── features/          - feature engineering хийгдсэн
│   └── splits/            - train/val/test хуваалт
├── envs/
│   └── portfolio_env.py   - Gym орчны үндсэн файл
├── models/
│   ├── agent.py           - Actor-Critic нейрон сүлжээ
│   └── checkpoints/       - сургалтын checkpoint-үүд
├── training/
│   ├── train.py           - сургалтын үндсэн скрипт
│   └── hyperparams/       - Optuna-ийн hyperparameter файлууд
├── evaluation/
│   ├── backtest.py        - backtesting скрипт
│   └── metrics.py         - Sharpe, Drawdown, Calmar тооцоол
├── deployment/
│   ├── inference.py       - FastAPI inference server
│   └── scheduler.py       - өдрийн арилжааны scheduler
├── notebooks/             - EDA, туршилтын notebook-үүд
├── tests/                 - unit тест
├── configs/               - YAML тохиргооны файлууд
├── mlruns/                - MLflow experiment logs
└── requirements.txt
```

## Tech Stack

- Python 3.11
- PyTorch 2.x — нейрон сүлжээ
- Stable-Baselines3 — PPO, SAC алгоритм
- Gymnasium — орчны интерфейс
- yfinance — зах зээлийн өгөгдөл
- pandas-ta — техник үзүүлэлт (RSI, MACD, Bollinger)
- MLflow — туршилт хянах
- Optuna — hyperparameter хайлт
- FastAPI — inference server
- Plotly / Dash — dashboard
- pytest — тест

## MDP Тодорхойлолт

**State:** [T=60 өдрийн market features] + [одоогийн жин] + [portfolio state]  
**Action:** Softmax-д оруулсан N+1 хэмжээст тасралтгүй вектор (N хөрөнгө + cash)  
**Reward:** alpha * log_return - beta * transaction_cost - gamma * drawdown  
**Episode:** 252 арилжааны өдөр (1 жил)

## Алгоритм

- Үе шат 1: PPO (Proximal Policy Optimization) — эхлэл, baseline
- Үе шат 2: SAC (Soft Actor-Critic) — харьцуулалт, сайжруулалт
- Эцсийн шийдвэр: `decisions/2026-05-14-rl-algorithm-choice.md`-д тайлбарласан

## Хөрөнгүүд

Анхдагч ажиллах хөрөнгийн жагсаалт (тохируулж болно):
AAPL, MSFT, GOOGL, AMZN, NVDA, META, JPM, JNJ, XOM, SPY

## Benchmark Стратегиуд

Дараах стратегиудтай зайлшгүй харьцуулна:
1. Buy and Hold
2. Equal Weight Rebalancing
3. Markowitz Mean-Variance
4. S&P 500 (SPY)

## KPI — Зорилтот Үзүүлэлтүүд

| Үзүүлэлт | Зорилтот утга |
|----------|--------------|
| Sharpe Ratio | > 1.0 |
| Maximum Drawdown | < 20% |
| Calmar Ratio | > 0.5 |
| Alpha (vs SPY) | > 3% жилд |

## Өгөгдлийн Хуваалт

| Хэсэг | Хугацаа | Зориулалт |
|-------|---------|----------|
| Train | 2010-2018 | Сургалт |
| Validation | 2019-2020 | Hyperparameter tuning |
| Test | 2021-2024 | Эцсийн үнэлгээ |

Data leakage-аас сэргийлэн rolling window-ийн тооцоолол ЗӨВХӨН өнгөрсөн өгөгдлийг ашиглана.

## Claude-д зориулсан дүрэм

### Ерөнхий

- Функц бүрт нэг мөр docstring заавал бичнэ (Монголоор эсвэл Англиар)
- Type hint бүх функцийн параметр, return-д заавал хэрэглэнэ
- Шинэ функц бичих бүрд `tests/` дотор харгалзах тест нэмнэ
- Туршилтын явцыг MLflow-д бүртгэхгүй бол туршилт тооцохгүй

### Өгөгдлийн аюулгүй байдал

- ХЭЗЭЭ Ч API key-г кодонд hardcode хийхгүй — `.env` файл ашиглана
- `.env` файлыг ХЭЗЭЭ Ч git-д commit хийхгүй — `.gitignore`-д байгаа эсэхийг шалгана
- yfinance-ийн raw өгөгдлийг `data/raw/`-д хадгалаад дахин татахгүй

### Data Leakage Сэргийлэлт

- Feature тооцооллын rolling window нь ЗӨВХӨН өнгөрсөн өгөгдлийг ашиглана
- Train/val/test split-ийн хойно feature тооцоолохгүй — split-ийн өмнө тооцоолсон байна
- Normalization параметр (mean, std) зөвхөн train set дээр тооцоолж, val/test-т apply хийнэ

### RL Орчны Зөвлөмж

- Орчны шинэ хувилбар бичих бүрд `check_env()` функцээр шалгана
- Reward-ийн утгыг log хийж хянана — explosion эсвэл collapse тохиолдвол шагналын функцийг засна
- Санамсаргүй агентээр (random policy) орчинг эхлэж шалгана

### Гүйцэтгэл

- Их хэмжээний өгөгдлийн форматад Parquet ашиглана, CSV биш
- Torch тооцооллыг GPU дээр ажиллуулах нөхцөл `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- Backtesting явцыг vectorize хийнэ, loop ашиглахгүй

### Commit Дүрэм

- Commit message Монголоор бичнэ
- Нэг commit-д нэг логик өөрчлөлт
- Туршилтын үр дүнгийн файлуудыг (`mlruns/`, `data/`) commit хийхгүй

## Одоогийн Байдал

Хөгжүүлэлт эхлэх шатанд байна. Үе шат 1: өгөгдлийн дамжуулах хоолой.
