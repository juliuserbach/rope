import unittest

from src.training.evaluation_scheduler import EvaluationSchedule


class TestEvaluationSchedule(unittest.TestCase):
    def test_should_eval_on_start_and_interval(self) -> None:
        schedule = EvaluationSchedule(eval_interval=5, log_interval=2, start_step=3)
        self.assertTrue(schedule.should_eval(3))
        self.assertFalse(schedule.should_eval(4))
        self.assertTrue(schedule.should_eval(5))
        self.assertTrue(schedule.should_eval(10))

    def test_should_eval_disabled(self) -> None:
        schedule = EvaluationSchedule(eval_interval=0, log_interval=2, start_step=1)
        self.assertFalse(schedule.should_eval(1))
        self.assertFalse(schedule.should_eval(10))

    def test_should_log_on_start_and_interval(self) -> None:
        schedule = EvaluationSchedule(eval_interval=0, log_interval=4, start_step=2)
        self.assertTrue(schedule.should_log(2))
        self.assertTrue(schedule.should_log(4))
        self.assertFalse(schedule.should_log(3))


if __name__ == "__main__":
    unittest.main()
