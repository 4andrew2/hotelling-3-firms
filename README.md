# 3-Point Hotelling City Model

Python implementation of the Hotelling location model with 3 firms.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e .
```

## Usage

```bash
python main.py
```

Results saved to `visualizations/case_1/`, `case_2/`, `case_3/`, `case_4/`

## Model

3 firms compete on [0, 1] interval with 1001 discrete customer locations. Customers choose the closest firm and demand splits equally if equidistant.

## Cases

1. Uniform demand, standard distance
2. Triangular demand (peak at 0.5)
3. Transport advantage in [0.4, 0.6] (distance x0.5)
4. Triangular demand + transport advantage

## Files

- `main.py` - Main script
- `cases.py` - Profit calculations
- `visualizations/` - Results
