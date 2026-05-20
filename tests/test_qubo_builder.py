import numbers

from src.qubo_builder import build_qubo


def test_qubo_shape_and_metadata():
    Q, offset, variable_names, _ = build_qubo()
    assert Q.shape[0] == Q.shape[1]
    assert Q.shape[0] == len(variable_names)
    assert len(variable_names) == 18
    assert isinstance(offset, numbers.Number)
