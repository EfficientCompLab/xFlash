import torch


def graph_bench(fn, reps=100, iters=9):
    # amortizes the ~4us Triton launch overhead, which dominates at these sizes
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        g.replay()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end) / reps)
    ts.sort()
    return ts[len(ts) // 2]   # ms, median


def paired(fa, fb, reps=21):
    # interleaved so clock drift cancels; judge close races by the delta signs
    a, b = [], []
    for r in range(reps):
        if r % 2 == 0:
            a.append(fa())
            b.append(fb())
        else:
            b.append(fb())
            a.append(fa())
    return a, b, [x - y for x, y in zip(a, b)]
