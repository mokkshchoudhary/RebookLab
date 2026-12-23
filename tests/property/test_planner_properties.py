from hypothesis import given
from hypothesis import strategies as st

from rebooklab.contracts.planning import Constraints
from rebooklab.contracts.world import Leg
from rebooklab.planning.planner import plan


@given(
    st.lists(
        st.tuples(
            st.text(alphabet="abcdefgh", min_size=1, max_size=5),
            st.integers(min_value=1, max_value=300),
            st.integers(min_value=1, max_value=300),
            st.integers(min_value=0, max_value=5000),
            st.integers(min_value=0, max_value=4),
        ),
        min_size=0,
        max_size=12,
        unique_by=lambda item: item[0],
    ),
    st.integers(min_value=0, max_value=300),
    st.integers(min_value=1, max_value=5),
)
def test_input_order_invariance_and_limit_monotonicity(
    rows: list[tuple[str, int, int, int, int]], latest: int, party: int
) -> None:
    legs = tuple(
        Leg(
            id=identifier,
            origin="O",
            destination="D",
            departs=departs,
            arrives=departs + 1,
            fare_extra_minor=fare,
            seats=seats,
        )
        for identifier, departs, _unused, fare, seats in rows
    )
    constraints = Constraints(origin="O", destination="D", party_size=party, latest_arrival=latest)
    baseline = plan(legs, constraints, 0)
    assert baseline == plan(tuple(reversed(legs)), constraints, 0)
    loosened = constraints.model_copy(update={"latest_arrival": latest + 1})
    assert {item.route_id for item in baseline.feasible} <= {item.route_id for item in plan(legs, loosened, 0).feasible}
