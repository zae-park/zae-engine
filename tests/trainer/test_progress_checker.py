import pytest

from zae_engine.trainer import ProgressChecker


def test_restore_epoch_preserves_step_and_allows_reset():
    progress = ProgressChecker()
    progress.update_step()
    progress.set_epoch(5)
    assert (progress.get_epoch(), progress.get_step()) == (5, 2)
    progress.update_epoch()
    assert progress.get_epoch() == 6
    progress.set_epoch(1)
    assert progress.get_epoch() == 1
    progress.init_state()
    assert (progress.get_epoch(), progress.get_step()) == (1, 1)


@pytest.mark.parametrize("invalid", [0, -1, 1.5, True, "2", None])
def test_invalid_epoch_preserves_state(invalid):
    progress = ProgressChecker()
    progress.set_epoch(3)
    with pytest.raises(ValueError, match="positive integer"):
        progress.set_epoch(invalid)
    assert progress.get_epoch() == 3
