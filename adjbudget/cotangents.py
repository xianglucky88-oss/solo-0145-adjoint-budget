from .vector import add_vectors, finite_vector


class Cotangents:
    def __init__(self, widths, work, spend=None):
        self.pending = {}
        self.widths = widths
        self.work = work
        self.cells = 0
        self.spend = spend

    def accumulate(self, key, contribution):
        value = finite_vector(contribution, self.widths[key])
        if key in self.pending:
            value = finite_vector(add_vectors(self.pending[key], value), self.widths[key])
        else:
            self.cells += len(value)
        self.pending[key] = value
        self.work.peak_gradient_cells = max(self.work.peak_gradient_cells, self.cells)
        if self.spend is not None:
            self.spend.gradient()

    def withdraw(self, key):
        value = self.pending.pop(key, None)
        if value is not None:
            self.cells -= len(value)
        return value
