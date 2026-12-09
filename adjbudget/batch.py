"""Per-request declarations for a batched differentiation run."""


def _target_tuple(wrt):
    """Return an explicit target tuple, or ``None`` for "all inputs"."""
    if wrt is None:
        return None
    return tuple(wrt)


class _Requested:
    """One loss request: which loss, its initial cotangent and its inputs."""

    __slots__ = ('loss', 'seed', 'wrt')

    def __init__(self, loss, seed=None, wrt=None):
        if not isinstance(loss, str) or not loss:
            raise ValueError('a loss request requires a nonempty loss key')
        self.loss = loss
        self.seed = seed
        self.wrt = _target_tuple(wrt)

    def __repr__(self):
        return f'{type(self).__name__}(loss={self.loss!r}, seed={self.seed!r}, wrt={self.wrt!r})'


class LossRequest(_Requested):
    """A named loss with an optional initial cotangent and selected inputs.

    ``seed`` is the initial gradient (cotangent) at the loss output; ``None``
    means the implicit ``1.0`` of a scalar loss.  ``wrt`` lists the inputs whose
    gradients are wanted; ``None`` selects every program input.  The loss may be
    any computed node, not only the program output.  Two requests may name the
    same loss with different initial gradients.
    """

    __slots__ = ()

    def as_tuple(self):
        return self.loss, self.seed, self.wrt


class LossGradient:
    """Result of one request, in submission order.

    ``value`` is the loss value, ``gradients`` maps every selected input to its
    gradient (zero for inputs that do not affect the loss), and ``work`` records
    the spend attributable to this request alone.  ``wrt`` is the submitted
    input selection (``None`` means every program input).
    """

    __slots__ = ('loss', 'seed', 'wrt', 'value', 'gradients', 'work')

    def __init__(self, loss, seed, wrt, value, gradients, work):
        self.loss = loss
        self.seed = seed
        self.wrt = wrt
        self.value = value
        self.gradients = gradients
        self.work = work

    def __getitem__(self, key):
        return self.gradients[key]

    @property
    def input_gradients(self):
        return self.gradients

    def __repr__(self):
        return (f'LossGradient(loss={self.loss!r}, value={self.value!r}, '
                f'gradients={dict(self.gradients)!r})')


class BatchGradients:
    """Result of a batch: per-request outputs, shared value and total spend.

    ``requests`` holds one :class:`LossGradient` per submitted request, in the
    same order.  ``values`` maps loss key to value.  ``work`` accounts for the
    whole batch, so shared forward branches are paid once; ``usage`` exposes the
    same numbers under the quota dimension names.
    """

    __slots__ = ('requests', 'values', 'work', 'limits')

    def __init__(self, requests, values, work, limits):
        self.requests = requests
        self.values = values
        self.work = work
        self.limits = limits

    def __len__(self):
        return len(self.requests)

    def __iter__(self):
        return iter(self.requests)

    def __getitem__(self, index):
        return self.requests[index]

    @property
    def gradients(self):
        return [request.gradients for request in self.requests]

    @property
    def usage(self):
        """Actual spend keyed by quota dimension."""
        return {
            'forward': self.work.forward_ops + self.work.rematerialized_ops,
            'reverse': self.work.reverse_ops,
            'gradient': self.work.peak_gradient_cells,
            'activation': self.work.peak_activation_cells,
        }

    @property
    def peak_gradient_cells(self):
        return self.work.peak_gradient_cells

    def __repr__(self):
        return (f'BatchGradients(requests={len(self.requests)}, '
                f'values={dict(self.values)!r}, usage={self.usage!r})')
