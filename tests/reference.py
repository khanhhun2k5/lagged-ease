from fractions import Fraction


def reference_sums(X, k, lag):
    p, n = len(X), len(X[0]) - lag
    Z = [[max(X[i][t : t + lag + 1]) for t in range(n)] for i in range(p)]
    counts = [[sum(Z[i][r] > Z[i][t] for r in range(n)) for t in range(n)] for i in range(p)]
    extremes = [
        [t for t in range(n) if sum(X[j][r] > X[j][t] for r in range(n)) < k] for j in range(p)
    ]
    sums = [[sum(counts[i][t] for t in extremes[j]) for i in range(p)] for j in range(p)]
    return sums, counts, extremes


def reference_distribution(scores):
    distribution = {}

    def visit(remaining, order, probability):
        if not remaining:
            distribution[order] = distribution.get(order, 0) + probability
            return
        worst = {i: max([scores[j][i] for j in remaining if j != i], default=0) for i in remaining}
        best = [i for i in remaining if worst[i] == min(worst.values())]
        for i in best:
            visit([v for v in remaining if v != i], order + (i,), probability / len(best))

    visit(list(range(len(scores))), (), Fraction(1))
    return distribution


class ScriptedChoice:
    def __init__(self, path):
        self.path = path
        self.step = 0
        self.probability = Fraction(1)
        self.sizes = []

    def choice(self, options):
        index = self.path[self.step] if self.step < len(self.path) else 0
        self.step += 1
        self.sizes.append(len(options))
        self.probability /= len(options)
        return options[index]


def observed_distribution(algorithm, scores):
    distribution, pending = {}, [[]]
    while pending:
        path = pending.pop()
        script = ScriptedChoice(path)
        order = tuple(int(i) for i in algorithm(scores, script))
        distribution[order] = distribution.get(order, 0) + script.probability
        full = path + [0] * (len(script.sizes) - len(path))
        for depth in range(len(path), len(full)):
            pending += [full[:depth] + [c] for c in range(1, script.sizes[depth])]
    return distribution
