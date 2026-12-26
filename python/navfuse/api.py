from .track import FilterTrack, Track


def smooth(log, init=None, **config):
    """Robust whole-log smoother. `config` overrides the defaults of the core, `init` is a first guess (nodes x 3)."""
    from . import _core

    return Track.from_core(_core.smooth(*log.arrays(), init, {"lever": log.lever, **config}))


def filter(log, **config):
    """Forward filter with a batch estimate of the initial pose. `config` overrides the defaults of the core."""
    from . import _core

    return FilterTrack.from_core(_core.filter(*log.arrays(), {"lever": log.lever, **config}))
