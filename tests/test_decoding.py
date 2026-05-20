from src.qubo_builder import decode_bitstring, get_encoding


def test_decode_expected_bitstring():
    # u1=3 -> 110, u2=2 -> 010, s1=0 -> 0000, s2=0 -> 00000, s3=2 -> 010
    bitstring = "110010000000000010"
    decoded = decode_bitstring(bitstring, get_encoding())
    assert decoded["u1"] == 3
    assert decoded["u2"] == 2
    assert decoded["x1"] == 30
    assert decoded["x2"] == 20
    assert decoded["s1"] == 0
    assert decoded["s2"] == 0
    assert decoded["s3"] == 2
