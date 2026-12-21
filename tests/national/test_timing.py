import numpy as np

from national.timing import trace_stats


def test_trace_is_relative_to_the_decision_and_preserves_gaps():
    trace = np.full((4, 73), 200.0)
    trace[:, 25] = 196
    trace[:, 27:] = 197
    trace[:, 33:] = 189
    trace[1, 4] = 201
    trace[2, 4] = 190
    trace[3, 26] = np.nan
    peak, steady, cross, onset = trace_stats(trace, np.full(4, 10.0))
    np.testing.assert_array_equal(peak, [True, False, True, True])
    np.testing.assert_array_equal(steady, [True, False, False, True])
    np.testing.assert_array_equal(cross, [9, 9, 9, np.nan])
    np.testing.assert_array_equal(onset, [3, 3, 3, np.nan])
