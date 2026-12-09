"""Whole-batch quotas for forward work, reverse work and gradient space.

Every quota belongs to the whole batch.  A quota of ``None`` means unlimited.
Exceeding any quota aborts the batch with :class:`BatchLimit`; the trainer
never receives partial per-request results.  ``BatchLimit`` derives from
:class:`~adjbudget.residency.ActivationLimit` so a caller that already handles
activation exhaustion can keep its handler.
"""

from .residency import ActivationLimit


_ALIASES = {
    'forward': ('forward', 'forward_ops', 'forward_budget', 'forward_quota',
                'forward_limit', 'fwd', 'max_forward_ops', 'forward_cells'),
    'reverse': ('reverse', 'reverse_ops', 'reverse_budget', 'reverse_quota',
                'reverse_limit', 'derivative', 'derivative_ops',
                'derivative_budget', 'derivative_limit', 'backward',
                'backward_ops', 'backward_budget', 'backward_limit', 'bwd',
                'max_reverse_ops', 'max_derivative_ops'),
    'gradient': ('gradient', 'gradient_cells', 'gradient_budget',
                 'gradient_quota', 'gradient_limit', 'gradient_space',
                 'intermediate', 'intermediate_gradient_cells',
                 'intermediate_gradient_budget', 'intermediate_budget',
                 'intermediate_gradient_limit', 'max_gradient_cells',
                 'max_intermediate_gradient_cells'),
    'activation': ('activation', 'activation_cells', 'activation_budget',
                   'activation_quota', 'activation_limit', 'memory',
                   'memory_budget', 'memory_limit'),
}


def _canonical(name):
    for dimension, aliases in _ALIASES.items():
        if name in aliases:
            return dimension
    return None


def _validate(dimension, value):
    if value is None or (type(value) is int and value >= 0):
        return value
    raise ValueError(f'batch {dimension} quota must be a nonnegative integer or None')


class BatchLimit(ActivationLimit):
    """A whole-batch quota (or its activation plan) could not be satisfied."""

    def __init__(self, dimension, allowed, observed=None, detail=''):
        self.dimension = dimension
        self.allowed = allowed
        self.observed = observed
        message = f'batch {dimension} quota {allowed} exceeded'
        if observed is not None:
            message += f' (observed {observed})'
        if detail:
            message += f': {detail}'
        super().__init__(message)


class BatchPlanLimit(BatchLimit):
    """The activation budget cannot hold a required node for the whole batch."""

    def __init__(self, allowed, detail=''):
        super().__init__('activation', allowed, detail=detail)


class BatchPlanLimit(BatchLimit):
    """The activation budget cannot hold a required node for the whole batch."""

    def __init__(self, allowed, detail=''):
        super().__init__('activation', allowed, detail=detail)


class BatchLimits:
    """Quotas for one batch.

    ``forward`` counts every forward evaluation, including rematerializations.
    ``reverse`` counts operator pull-backs.  ``gradient`` bounds the peak
    number of intermediate cotangent cells alive during a reverse sweep.
    ``activation`` is an optional activation budget for the shared forward
    interpreter (``Executor.differentiate_batch(budget=...)`` overrides it).

    Keyword aliases such as ``forward_limit``, ``backward_ops`` or
    ``max_intermediate_gradient_cells`` are accepted as well.
    """

    __slots__ = ('_values',)

    def __init__(self, forward=None, reverse=None, gradient=None,
                 activation=None, /, **aliases):
        if isinstance(forward, dict) and reverse is None and gradient is None \
                and activation is None and not aliases:
            aliases = dict(forward)
            forward = None
        elif isinstance(forward, (tuple, list)) and reverse is None \
                and gradient is None and activation is None and not aliases:
            items = list(forward)
            if len(items) not in (3, 4):
                raise ValueError('quota tuples must hold forward, reverse and '
                                 'gradient values (optionally activation)')
            forward, reverse, gradient = items[:3]
            if len(items) == 4:
                activation = items[3]
        values = {'forward': forward, 'reverse': reverse,
                  'gradient': gradient, 'activation': activation}
        for name, value in aliases.items():
            dimension = _canonical(name)
            if dimension is None:
                raise TypeError(f'unknown batch quota {name!r}')
            if values[dimension] is not None and value is not None:
                raise TypeError(f'conflicting batch {dimension} quotas')
            if values[dimension] is None:
                values[dimension] = value
        for dimension, value in values.items():
            values[dimension] = _validate(dimension, value)
        object.__setattr__(self, '_values', values)

    @classmethod
    def merge(cls, *values):
        """Combine quota sources; a later non-``None`` value wins."""
        result = cls()
        for value in values:
            if value is not None:
                result = result.merged(value)
        return result

    @classmethod
    def from_value(cls, value, **aliases):
        if value is None:
            base = cls(**aliases)
        elif isinstance(value, cls):
            if aliases:
                raise TypeError('cannot combine BatchLimits with quota keywords')
            return value
        elif isinstance(value, dict):
            if aliases:
                raise TypeError('cannot combine a quota mapping with quota keywords')
            base = cls(**value)
        elif isinstance(value, (tuple, list)):
            if aliases:
                raise TypeError('cannot combine quota tuples with quota keywords')
            if len(value) not in (3, 4):
                raise ValueError('quota tuples must hold forward, reverse and '
                                 'gradient values (optionally activation)')
            base = cls(*value)
        else:
            raise TypeError('batch quotas must be BatchLimits, a mapping, a '
                            'tuple/list or None')
        if aliases:
            return base.merged(cls(**aliases))
        return base

    def merged(self, other):
        """Overlay the values set in ``other`` on top of these quotas."""
        other = self.from_value(other)
        values = dict(self._values)
        for dimension, value in other._values.items():
            if value is not None:
                values[dimension] = value
        return BatchLimits(**values)

    @property
    def forward(self):
        return self._values['forward']

    @property
    def reverse(self):
        return self._values['reverse']

    @property
    def gradient(self):
        return self._values['gradient']

    @property
    def activation(self):
        return self._values['activation']

    forward_ops = forward
    reverse_ops = reverse
    gradient_cells = gradient
    activation_cells = activation
    derivative = reverse
    intermediate = gradient

    def as_dict(self):
        return dict(self._values)

    def __iter__(self):
        return iter(self._values.values())

    def __eq__(self, other):
        return isinstance(other, BatchLimits) and self._values == other._values

    def __repr__(self):
        return 'BatchLimits(' + ', '.join(
            f'{key}={value!r}' for key, value in self._values.items()) + ')'


class Spend:
    """Live quota checker wired into the shared interpreter and reverse sweep."""

    __slots__ = ('limits', 'work')

    def __init__(self, limits, work):
        self.limits = limits
        self.work = work

    def forward(self):
        limit = self.limits.forward
        observed = self.work.forward_ops + self.work.rematerialized_ops
        if limit is not None and observed > limit:
            raise BatchLimit('forward', limit, observed)

    def reverse(self):
        limit = self.limits.reverse
        observed = self.work.reverse_ops
        if limit is not None and observed > limit:
            raise BatchLimit('reverse', limit, observed)

    def gradient(self):
        limit = self.limits.gradient
        observed = self.work.peak_gradient_cells
        if limit is not None and observed > limit:
            raise BatchLimit('gradient', limit, observed)
