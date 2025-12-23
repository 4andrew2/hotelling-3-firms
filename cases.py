import numpy as np
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator

N_POINTS = 1001

CUSTOMERS_ARRAY = np.linspace(0, 1, N_POINTS)
DEMAND_WEIGHTS_UNIFORM = np.ones(N_POINTS)
DEMAND_WEIGHTS_TRIANGULAR = np.where(
    CUSTOMERS_ARRAY <= 0.5, 
    2 * CUSTOMERS_ARRAY, 
    2 * (1 - CUSTOMERS_ARRAY)
)


@njit
def _calc_market_shares_numba(distances, demand_weights, tolerance=1e-10):
    n_firms = distances.shape[0]
    n_customers = distances.shape[1]
    market_shares = np.zeros(n_firms)
    
    for customer_idx in range(n_customers):
        min_dist = distances[0, customer_idx]
        for firm_idx in range(1, n_firms):
            if distances[firm_idx, customer_idx] < min_dist:
                min_dist = distances[firm_idx, customer_idx]
        
        num_at_min = 0
        for firm_idx in range(n_firms):
            if abs(distances[firm_idx, customer_idx] - min_dist) < tolerance:
                num_at_min += 1
        
        demand_share = demand_weights[customer_idx] / num_at_min
        for firm_idx in range(n_firms):
            if abs(distances[firm_idx, customer_idx] - min_dist) < tolerance:
                market_shares[firm_idx] += demand_share
    
    return market_shares


def calc_profit_case1(f_1, f_2, f_3):
    if not (0 <= f_1 <= 1 and 0 <= f_2 <= 1 and 0 <= f_3 <= 1):
        raise ValueError("All firm positions must be in [0, 1] interval")
    
    distances = np.array([
        np.abs(CUSTOMERS_ARRAY - f_1),
        np.abs(CUSTOMERS_ARRAY - f_2),
        np.abs(CUSTOMERS_ARRAY - f_3)
    ])
    
    market_shares = _calc_market_shares_numba(distances, DEMAND_WEIGHTS_UNIFORM)
    market_shares /= np.sum(DEMAND_WEIGHTS_UNIFORM)
    
    return tuple(market_shares)


def calc_profit_case2(f_1, f_2, f_3):
    if not (0 <= f_1 <= 1 and 0 <= f_2 <= 1 and 0 <= f_3 <= 1):
        raise ValueError("All firm positions must be in [0, 1] interval")
    
    distances = np.array([
        np.abs(CUSTOMERS_ARRAY - f_1),
        np.abs(CUSTOMERS_ARRAY - f_2),
        np.abs(CUSTOMERS_ARRAY - f_3)
    ])
    
    market_shares = _calc_market_shares_numba(distances, DEMAND_WEIGHTS_TRIANGULAR)
    market_shares /= np.sum(DEMAND_WEIGHTS_TRIANGULAR)
    
    return tuple(market_shares)


def _calculate_transport_distance(customer, firm):
    if customer == firm:
        return 0.0
    
    if customer > firm:
        customer, firm = firm, customer
    
    if firm <= 0.4 or customer >= 0.6:
        return firm - customer
    
    if customer >= 0.4 and firm <= 0.6:
        return (firm - customer) * 0.5
    
    if customer < 0.4 and firm <= 0.6:
        return (0.4 - customer) + (firm - 0.4) * 0.5
    
    if customer >= 0.4 and firm > 0.6:
        return (0.6 - customer) * 0.5 + (firm - 0.6)
    
    return (0.4 - customer) + 0.2 * 0.5 + (firm - 0.6)


def calc_profit_case3(f_1, f_2, f_3):
    if not (0 <= f_1 <= 1 and 0 <= f_2 <= 1 and 0 <= f_3 <= 1):
        raise ValueError("All firm positions must be in [0, 1] interval")
    
    distances = np.zeros((3, N_POINTS))
    for i, customer in enumerate(CUSTOMERS_ARRAY):
        distances[0, i] = _calculate_transport_distance(customer, f_1)
        distances[1, i] = _calculate_transport_distance(customer, f_2)
        distances[2, i] = _calculate_transport_distance(customer, f_3)
    
    market_shares = _calc_market_shares_numba(distances, DEMAND_WEIGHTS_UNIFORM)
    market_shares /= np.sum(DEMAND_WEIGHTS_UNIFORM)
    
    return tuple(market_shares)


def calc_profit_case4(f_1, f_2, f_3):
    if not (0 <= f_1 <= 1 and 0 <= f_2 <= 1 and 0 <= f_3 <= 1):
        raise ValueError("All firm positions must be in [0, 1] interval")
    
    distances = np.zeros((3, N_POINTS))
    for i, customer in enumerate(CUSTOMERS_ARRAY):
        distances[0, i] = _calculate_transport_distance(customer, f_1)
        distances[1, i] = _calculate_transport_distance(customer, f_2)
        distances[2, i] = _calculate_transport_distance(customer, f_3)
    
    market_shares = _calc_market_shares_numba(distances, DEMAND_WEIGHTS_TRIANGULAR)
    market_shares /= np.sum(DEMAND_WEIGHTS_TRIANGULAR)
    
    return tuple(market_shares)


CASE_FUNCTIONS = {
    'case1': calc_profit_case1,
    'case2': calc_profit_case2,
    'case3': calc_profit_case3,
    'case4': calc_profit_case4,
}

CASE_DESCRIPTIONS = {
    'case1': 'Uniform demand, standard distance',
    'case2': 'Triangular demand (peak at 0.5)',
    'case3': 'Transport advantage [0.4, 0.6], distance x0.5',
    'case4': 'Triangular demand + transport advantage [0.4, 0.6]',
}

if NUMBA_AVAILABLE:
    dummy_distances = np.random.rand(3, N_POINTS)
    dummy_weights = np.ones(N_POINTS)
    _ = _calc_market_shares_numba(dummy_distances, dummy_weights)
    for case_func in CASE_FUNCTIONS.values():
        _ = case_func(0.25, 0.5, 0.75)

