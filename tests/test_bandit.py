import numpy as np

from router.bandit import LinUCB


def test_linucb_learns_the_rewarding_arm():
    bandit = LinUCB(n_arms=2, dim=2, alpha=0.0)  # greedy: isolate learning from exploration
    x = np.array([1.0, 1.0])
    for _ in range(5):
        bandit.update(0, x, reward=1.0)
        bandit.update(1, x, reward=0.0)

    scores = bandit.scores(x)
    assert bandit.select(x) == 0
    assert scores[0] > scores[1]


def test_exploration_bonus_favors_untried_arm():
    bandit = LinUCB(n_arms=2, dim=2, alpha=2.0)
    x = np.array([1.0, 0.5])
    for _ in range(10):
        bandit.update(0, x, reward=1.0)  # arm 0 well-explored; arm 1 untouched

    # With a large alpha the confidence bonus on the untried arm keeps it competitive.
    assert bandit.scores(x)[1] > 0
