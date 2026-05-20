from src.classical_solver import solve_slsqp


def test_slsqp_solves_successfully():
    result = solve_slsqp()
    assert result["success"] is True
    assert result["feasible"] is True
    assert abs(result["x1"] - 30) < 1e-4
    assert abs(result["x2"] - 20) < 1e-4
    assert abs(result["profit"] - 2170) < 1e-4
