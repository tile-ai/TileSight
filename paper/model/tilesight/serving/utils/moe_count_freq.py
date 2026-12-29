import logging
import numpy as np

log = logging.getLogger(__name__) 


def count_expert_frequency_flatten(flat_numpy: np.ndarray, total_experts: int, group_tokens: int) -> np.ndarray:
    assert flat_numpy.ndim == 2, "expected a 2-D array [tokens, num_activated_experts]"
    assert group_tokens > 0, "group_tokens must be a positive integer"
    tokens, k = flat_numpy.shape
    num_groups = (tokens + group_tokens - 1) // group_tokens
    freq_matrix = np.zeros((num_groups, total_experts), dtype=int)
    for g in range(num_groups):
        start = g * group_tokens
        end = min(start + group_tokens, tokens)
        for t in range(start, end):
            for expert in flat_numpy[t]:
                if 0 <= expert < total_experts:
                    freq_matrix[g, expert] += 1
    return freq_matrix


def build_group_index(total_experts: int, EP: int) -> np.ndarray:
    expert_ids = np.arange(total_experts)
    group_ids = (expert_ids * EP) // total_experts
    return np.clip(group_ids, 0, EP - 1)


def aggregate_freq_by_groups(freq_matrix: np.ndarray, group_ids: np.ndarray, EP: int) -> np.ndarray:
    N, total_experts = freq_matrix.shape
    assert group_ids.shape[0] == total_experts
    out = np.zeros((N, EP), dtype=freq_matrix.dtype)
    for g in range(EP):
        cols = (group_ids == g)
        if np.any(cols):
            out[:, g] = freq_matrix[:, cols].sum(axis=1)
    return out


def count_expert_frequency_flatten_wrapper(flatten_numpy: np.ndarray, group_tokens: int, total_experts: int, EP: int) -> np.ndarray:

    assert flatten_numpy.ndim == 2, "flatten_numpy must be 2-D [tokens, num_activated_experts]"
    num_tokens, num_activated_experts = flatten_numpy.shape

    freq = count_expert_frequency_flatten(flatten_numpy, total_experts, group_tokens)
    

    group_ids = build_group_index(total_experts, EP)
    freq_groups  = aggregate_freq_by_groups(freq, group_ids, EP)  # [num_groups, EP]

    expected_freq = (group_tokens * num_activated_experts) / total_experts 
    expected_group_freq = (group_tokens * num_activated_experts) / EP

    repeat_times =freq_groups.shape[0]
    
    log.info("tokens per ep parallel group: %s", group_tokens)
    log.info("expected each expert activated times: %s, expected each device activated times: %s", expected_freq, expected_group_freq)
    log.info("repeat_times(dp * sp): %s", repeat_times)


    max_activated_experts_times_per_device = np.max(freq_groups)
    log.info("max activated tokens per device: %s", max_activated_experts_times_per_device)

    expert_row = extract_expert_row_for_max(flatten_numpy, group_tokens, total_experts, EP)

    log.info("expert_row: %s", expert_row)
    


    return expert_row


def extract_expert_row_for_max(
    flatten_numpy: np.ndarray,
    group_tokens: int,
    total_experts: int,
    EP: int,
):
    assert flatten_numpy.ndim == 2, "flatten_numpy must be 2-D [tokens, num_activated_experts]"
    assert group_tokens > 0, "group_tokens must be a positive integer"
    assert total_experts % EP == 0, "total_experts must be divisible by EP"

    freq = count_expert_frequency_flatten(flatten_numpy, total_experts, group_tokens)
    group_ids = build_group_index(total_experts, EP)
    freq_groups = aggregate_freq_by_groups(freq, group_ids, EP)  # [num_groups, EP]

    flat_idx = np.argmax(freq_groups)
    group_idx, ep_idx = np.unravel_index(flat_idx, freq_groups.shape)

    cols = (group_ids == ep_idx)
    expert_row = freq[group_idx, cols]

    if int(expert_row.sum()) != int(freq_groups[group_idx, ep_idx]):
        log.warning("expert_row does not sum to the aggregated count: %s != %s", expert_row.sum(), freq_groups[group_idx, ep_idx])


    return expert_row
