from src.server.interruptions import InterruptionLimiter


def test_refuses_after_the_limit_until_the_window_passes():
    limiter = InterruptionLimiter(3, 600)
    for t in (0, 10, 20):
        assert limiter.retry_after("u", now=t) == 0
        limiter.record("u", now=t)
    assert limiter.retry_after("u", now=30) == 570
    assert limiter.retry_after("u", now=600) == 0
    assert limiter.retry_after("other", now=30) == 0
