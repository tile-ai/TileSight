import logging
import math
from tilesight.serving.parallelism.parallel import ParallelScheme

log = logging.getLogger(__name__) 


# def allocate_ep(bs: int, seq: int, parallel: ParallelScheme):
def allocate_ep(parallel: ParallelScheme, bs: int, seq: int):

    def find_proper_factors(n: int) -> list:
        factors = []
        divisor = 2
        while n > 1 and divisor < 100:
            while n % divisor == 0:
                factors.append(divisor)
                n //= divisor
            divisor += 1
        if not factors and n > 1:
            factors.append(n)
        return factors
        
    # allocate ep for input activations

    shard_bs = math.ceil(bs / parallel.dp)
    shard_seq = math.ceil(seq / parallel.sp)

    target_ep = parallel.ep
    if target_ep <= 1:
        log.info("allocate_ep -> target_ep=%s, ep1=%s, ep2=%s", target_ep, 1, 1)
        parallel.ep1 = 1
        parallel.ep2 = 1
        return parallel
    factors = find_proper_factors(target_ep)

    ep1 = 1
    ep2 = 1

    for f in factors:
        if shard_seq % f == 0:
            shard_seq //= f
            ep2 *= f
        elif shard_bs % f == 0:
            shard_bs //= f
            ep1 *= f
        else:
            continue

    log.info("allocate_ep -> target_ep=%s, ep1=%s, ep2=%s", target_ep, ep1, ep2)
    parallel.ep1 = ep1
    parallel.ep2 = ep2
    return parallel
