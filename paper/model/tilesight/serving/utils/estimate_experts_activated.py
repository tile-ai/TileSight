

def estimate_experts_activated(num_tokens_per_device: int, num_experts_per_device: int):
    few_activated_times = num_tokens_per_device // num_experts_per_device
    more_activated_times = few_activated_times + 1

    num_more_activated_experts = num_tokens_per_device - few_activated_times * num_experts_per_device
    num_few_activated_experts = num_experts_per_device - num_more_activated_experts

    return num_few_activated_experts, few_activated_times, num_more_activated_experts, more_activated_times
