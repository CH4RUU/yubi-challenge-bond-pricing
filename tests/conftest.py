from datetime import date
from decimal import Decimal

import pytest
from hypothesis import HealthCheck, settings

from bondengine.dates import BDC, Calendar
from bondengine.daycount import DayCount
from bondengine.instrument import TermSheet

settings.register_profile("ci", max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("ci")


def make(**kw):
    base = dict(bond_id="T", issue_date=date(2020, 1, 15), maturity_date=date(2030, 1, 15),
                coupon_rate=Decimal("0.06"), frequency=2, day_count=DayCount.THIRTY_360_BOND,
                bdc=BDC.UNADJUSTED, calendar=Calendar())
    base.update(kw)
    return TermSheet(**base)


@pytest.fixture
def mk():
    return make
