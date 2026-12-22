import tempfile
import unittest
from mneme.local import open_store


class Updates(unittest.TestCase):
    def test_checked_update(self):
        with tempfile.TemporaryDirectory() as path:
            db = open_store(path)
            self.addCleanup(db.shutdown)
            key = 'atlas.timeout'
            db.save('Atlas timeout은 30초이다', memory_key=key, value='30초')
            for message in ['Atlas timeout 45초로 바꿀까?', 'Atlas timeout 45개로 변경했어', '오늘만 Atlas timeout 45초로 변경했어']:
                self.assertIsNone(db.correct_turn(key, message))
            self.assertEqual(db.correct_turn(key, 'Atlas timeout 45초로 변경했어').value, '45초')
            self.assertIsNone(db.correct_turn(key, 'Atlas timeout 60초로 변경했어', verify=lambda *a: False))

    def test_units(self):
        from mneme.quantity import reconcile
        self.assertEqual(reconcile('주 5회', '3회'), '5회')
        self.assertEqual(reconcile('30 books', '12권'), '30권')
        self.assertIsNone(reconcile('3시간', '5회'))
