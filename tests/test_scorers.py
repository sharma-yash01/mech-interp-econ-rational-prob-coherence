import tempfile
import unittest
from y1.guards import Blocked
from y1.profile.vendor import verify


class Scorers(unittest.TestCase):
    def test_no_silent_reimplementation(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(Blocked,"original andrews_scorers.py"):verify(d)
