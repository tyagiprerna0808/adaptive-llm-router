from router.features import DIM, featurize


def test_featurize_shape_and_determinism():
    v1 = featurize("hello world")
    v2 = featurize("hello world")
    assert v1.shape == (DIM,)
    assert (v1 == v2).all()
    assert v1[0] == 1.0  # bias term


def test_code_and_question_flags():
    code = featurize("def f(x): return x")
    assert code[2] == 1.0  # code-ness
    question = featurize("What is this?")
    assert question[3] == 1.0  # question mark
    assert featurize("plain text")[2] == 0.0
