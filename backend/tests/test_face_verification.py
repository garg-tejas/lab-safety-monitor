from eval.face_verification import verification_rates


def test_rates():
    rates = verification_rates([0.9, 0.4, 0.6, 0.1], [1, 1, 0, 0], 0.5)
    assert (rates["true_accept_rate"], rates["false_accept_rate"], rates["accuracy"]) == (0.5, 0.5, 0.5)
