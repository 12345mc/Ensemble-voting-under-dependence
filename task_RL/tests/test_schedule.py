from rl_stage2.adapters.legacy import load_bank
from rl_stage2.data.schedule import TaskSchedule


def test_covered_epoch_and_resume():
    bank = load_bank("train")
    first = TaskSchedule(bank, seed=11, variant="coverage")
    chosen = first.next(73)
    copy = TaskSchedule(bank, seed=11, variant="coverage")
    copy.load_state_dict(first.state_dict())
    followup = first.next(1536)
    assert followup == copy.next(1536)
    assert sorted(index for index, _ in chosen + followup) == list(range(1536))
    assert len(first.next(128)) == 128 and first.epoch == 2


def test_replacement_sampling_is_seeded():
    bank = load_bank("train")
    first = TaskSchedule(bank, seed=22, variant="replacement")
    copy = TaskSchedule(bank, seed=22, variant="replacement")
    assert first.next(70) == copy.next(70)
    assert not first.order.size and first.epoch == 0
