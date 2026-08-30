"""Rule-engine tests driven by hand-built equity paths.

Each test constructs days whose outcome under the Topstep rules is known by
inspection, so a regression in the rule logic shows up as a failing assertion
rather than as a slightly different pass rate nobody notices.
"""
import pytest

from orb.config import TOPSTEP_50K
from orb.propfirm import CombineOutcome, DaySummary, simulate_combine


def day(final, low=None, high=None, max_dd=None):
    low = final if low is None else low
    high = max(final, 0.0) if high is None else high
    max_dd = abs(min(0.0, low)) if max_dd is None else max_dd
    return DaySummary("d", final, low, high, max_dd)


def test_reaching_the_target_with_even_days_passes():
    days = [day(400)] * 10          # +$4,000 total, best day is 10% of it
    o = simulate_combine(days, TOPSTEP_50K, contracts=1)
    assert o.passed and o.fail_reason is None
    assert o.days_used == 8          # $3,000 target reached on the 8th day


def test_max_loss_limit_breach_fails():
    days = [day(-700, low=-700)] * 5
    o = simulate_combine(days, TOPSTEP_50K, contracts=1)
    assert o.failed and o.fail_reason == "mll"


def test_intraday_excursion_can_bust_even_on_a_winning_day():
    """The daily total is positive but the path dipped below the floor."""
    days = [day(+100, low=-2_500)]
    o = simulate_combine(days, TOPSTEP_50K.with_rta(False), contracts=1)
    assert o.failed and o.fail_reason == "mll"


def test_consistency_rule_blocks_a_single_huge_day():
    """One day supplying more than half the profit cannot complete the account."""
    days = [day(2_900), day(250), day(250)]
    o = simulate_combine(days, TOPSTEP_50K, contracts=1)
    assert not o.passed
    assert o.winning_days >= TOPSTEP_50K.min_winning_days   # not the blocker
    assert o.blocked_by_consistency
    assert o.consistency_ratio > TOPSTEP_50K.consistency_pct


def test_consistency_unblocks_once_other_days_catch_up():
    days = [day(2_900)] + [day(400)] * 12
    o = simulate_combine(days, TOPSTEP_50K, contracts=1)
    assert o.passed
    assert o.consistency_ratio <= TOPSTEP_50K.consistency_pct


def test_daily_loss_limit_lockout_caps_the_day():
    """Under the lockout reading the day stops at -$1,000 rather than -$1,800."""
    days = [day(-1_800, low=-1_800), day(600), day(600), day(600),
            day(600), day(600), day(600), day(600), day(600), day(600)]
    o = simulate_combine(days, TOPSTEP_50K, contracts=1, dll_action="lockout")
    assert o.fail_reason != "dll"


def test_daily_loss_limit_can_be_made_fatal():
    days = [day(-1_200, low=-1_200)]
    o = simulate_combine(days, TOPSTEP_50K, contracts=1, dll_action="fail")
    assert o.failed and o.fail_reason == "dll"


def test_no_daily_limit_when_rta_is_off():
    days = [day(-1_200, low=-1_200)]
    o = simulate_combine(days, TOPSTEP_50K.with_rta(False), contracts=1,
                         dll_action="fail")
    assert o.fail_reason != "dll"


def test_minimum_winning_days_is_enforced():
    """One enormous day clears the target but not the two-winning-day rule."""
    days = [day(5_000)]
    o = simulate_combine(days, TOPSTEP_50K, contracts=1)
    assert not o.passed
    assert o.winning_days < TOPSTEP_50K.min_winning_days


def test_floor_trails_up_but_locks_at_the_starting_balance():
    """After enough profit the limit stops trailing, so a later slide down to
    breakeven does not immediately end the account."""
    days = [day(500)] * 6 + [day(-400, low=-400)] * 3
    o = simulate_combine(days, TOPSTEP_50K.with_rta(False), contracts=1)
    assert o.fail_reason != "mll"


def test_contracts_scale_the_outcome():
    """Two contracts reach the target in roughly half the days."""
    days = [day(200)] * 40
    one = simulate_combine(days, TOPSTEP_50K, contracts=1)
    two = simulate_combine(days, TOPSTEP_50K, contracts=2)
    assert one.passed and two.passed
    assert two.days_used < one.days_used


def test_intraday_trailing_is_stricter_than_end_of_day():
    """A day that spikes up then gives it all back survives end-of-day trailing
    but not intraday trailing."""
    d = day(0.0, low=-100, high=2_200, max_dd=2_300)
    eod = simulate_combine([d] * 3, TOPSTEP_50K.with_trailing("eod_closed"), 1)
    intra = simulate_combine([d] * 3, TOPSTEP_50K.with_trailing("intraday_unrealized"), 1)
    assert eod.fail_reason != "mll"
    assert intra.failed and intra.fail_reason == "mll"
