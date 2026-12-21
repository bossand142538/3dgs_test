"""Choose distinct source frames across the whole clip for a Studio frame budget."""
from fractions import Fraction


def holdout_positions(count, interval=13):
    """Reserve every orientation at the same physical exposure."""
    if interval<2 or count<2:
        raise ValueError("Need at least two distinct captures")
    return range(min(interval//2,(count-1)//2),count,interval)


def sampling_plan(stream, duration, requested):
    count = stream.get("nb_frames")
    if str(count).isdigit() and int(count) > 1:
        total = int(count)
        used = min(requested, total)
        # The last selected frame is the last source frame, including short clips.
        select = f"select='eq(n,round(selected_n*{total - 1}/{used - 1}))'"
        return select, used, (used - 1) / (duration * (1 - 1 / total))
    select, rate = rate_sampling_plan(stream, requested / duration)
    return select, requested, rate


def rate_sampling_plan(stream, requested_rate):
    try:
        native = float(Fraction(stream["avg_frame_rate"]))
    except (ValueError, ZeroDivisionError, KeyError):
        native = 0
    rate = min(requested_rate, native) if native > 0 else requested_rate
    # VFR containers may omit a frame count. Take the first real image in each time bin.
    select = f"select='isnan(prev_selected_t)+gt(floor((t-start_t)*{rate}+1e-8),floor((prev_selected_t-start_t)*{rate}+1e-8))'"
    return select, rate
