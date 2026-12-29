import math


def a_m_refined(m: float) -> float:
    if m <= 1.0:
        return 0.0

    L = math.log(m)
    
    sqrt_2L = math.sqrt(2 * L)
    
    return sqrt_2L - (math.log(L) + math.log(4 * math.pi)) / (2 * sqrt_2L)


def qwen_sigma(M, n, EP, T):
    if EP < 2:
        return 0.0
        
    p = 1 / EP
    
    if M <= 1 or M == n:
        var_per_token = 0.0
    else:
        finite_pop_correction = (M - n) / (M - 1)
        var_per_token = n * p * (1 - p) * finite_pop_correction
        
    return math.sqrt(T * var_per_token)


def deepseek_sigma_ep8_aligned(T):
    return math.sqrt(max(0.0, T))


def estimate_moe_routing_max(M, n, EP, T, R, method="qwen"):
    if EP <= 0:
        print("Warning: EP must be >= 1. Returning 0.")
        return 0.0

    mu = T * n / EP
    
    if EP == 1:
        return mu
        
    if method == "qwen":
        sigma = qwen_sigma(M, n, EP, T)
    elif method == "deepseek":
        if EP != 8:
            print(f"Warning: Using deepseek_sigma_ep8_aligned, but EP is {EP} (not 8).")
        sigma = deepseek_sigma_ep8_aligned(T)
    else:
        raise ValueError(f"Unknown method: {method}")

    m_eff = (EP - 1) * R
    am = a_m_refined(m_eff)
    
    return mu + sigma * am


def estimate_moe_routing_imbalance_overhead(M, n, EP, T, R, method="qwen"):
    if EP <= 0:
        print("Warning: EP must be >= 1. Returning 1.0 (no overhead).")
        return 1.0

    if EP == 1:
        return 1.0
        
    mu = T * n / EP
    
    if mu == 0.0:
        return 1.0
        
    if method == "qwen":
        sigma = qwen_sigma(M, n, EP, T)
    elif method == "deepseek":
        if EP != 8:
            print(f"Warning: Using deepseek_sigma_ep8_aligned, but EP is {EP} (not 8).")
        sigma = deepseek_sigma_ep8_aligned(T)
    else:
        raise ValueError(f"Unknown method: {method}")
        
    m_eff = (EP - 1) * R
    am = a_m_refined(m_eff)
    
    return 1.0 + sigma * am / mu
