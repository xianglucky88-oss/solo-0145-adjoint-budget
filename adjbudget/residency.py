from .eviction import discardable


class ActivationLimit(ValueError):
    pass


class Workspace:
    def __init__(self, plan, work):
        self.values = {}
        self.cells = 0
        self.plan = plan
        self.work = work
        self.priority = {key: index for index, key in enumerate(plan.preferred)}

    def make_room(self, key, needed, protected):
        if needed + sum(len(self.values[k]) for k in protected if k in self.values) > self.plan.budget:
            raise ActivationLimit(f'activation budget cannot evaluate {key!r} with its live operands')
        for victim in discardable(self.values, protected, self.priority):
            if self.cells + needed <= self.plan.budget:
                break
            self.cells -= len(self.values.pop(victim))
            self.work.activation_evictions += 1

    def store(self, key, value):
        self.values[key] = value
        self.cells += len(value)
        self.work.peak_activation_cells = max(self.work.peak_activation_cells, self.cells)
