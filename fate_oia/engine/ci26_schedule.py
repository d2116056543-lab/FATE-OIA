"""Explicit optimization horizon, end point and independent averaging window."""


def training_plan(opt, epochs=None):
    window = list(opt['average_epochs'])
    horizon = opt['horizon']
    if not window or not all(type(n) is int and n > 0 for n in [*window, horizon]):
        raise ValueError('Epochs must be positive integers')
    if window != list(range(window[0], window[-1]+1)):
        raise ValueError('Expected an ordered contiguous average window')
    # The historical protocol deliberately stopped at the end of its averaging window.
    end = window[-1] if epochs is None else epochs
    if type(end) is not int or not window[-1] <= end <= horizon:
        raise ValueError('Training must include the window and not exceed the LR horizon')
    return dict(epochs=end, horizon=horizon, window=window,
                tag='base_avg%02d_%02d' % (window[0], window[-1]))
