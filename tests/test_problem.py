from src.problem import constraint_violation_x, is_feasible_x, objective_x, profit_x


def test_expected_continuous_solution_values():
    assert profit_x(30, 20) == 2170
    assert objective_x(30, 20) == -2170
    assert constraint_violation_x(30, 20) == 0
    assert is_feasible_x(30, 20) is True
