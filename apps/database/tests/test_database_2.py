import unittest

class TestTODO(unittest.TestCase):

    def test_my_first(self) -> None:
        gold = 12
        self.assertEqual(12, gold)
