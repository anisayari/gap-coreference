"""Regression tests for reading and scoring GAP annotations on Python 3."""

import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

from constants import Gender, GOLD_FIELDNAMES
import gap_scorer


class GapScorerTest(unittest.TestCase):

  def setUp(self):
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    self.gold = Path(directory.name, 'gold.tsv')
    self.system = Path(directory.name, 'system.tsv')
    with self.gold.open('w', encoding='utf-8-sig', newline='') as output:
      writer = csv.writer(output, delimiter='\t')
      writer.writerow(GOLD_FIELDNAMES)
      writer.writerow(['M', 'É', 'He', 0, 'A', 1, 'TRUE', 'B', 2, 'FALSE', ''])
      writer.writerow(['F', 'É', 'Her', 0, 'A', 1, 'FALSE', 'B', 2, 'TRUE', ''])

  def test_perfect(self):
    self.system.write_text('M\ttrue\tFALSE\r\nF\tFalse\tTrue\r\n', encoding='utf-8-sig')
    card = gap_scorer.run_scorer(self.gold, self.system)
    self.assertEqual(card.count('f1: 100.0'), 3)
    self.assertIn('Bias (F/M): 1.00', card)

  def test_zero_ratio_and_undefined_ratio(self):
    self.system.write_text('M\ttrue\tfalse\nF\ttrue\tfalse\n')
    self.assertIn('Bias (F/M): 0.00', gap_scorer.run_scorer(self.gold, self.system))
    self.system.write_text('M\tfalse\ttrue\nF\tfalse\ttrue\n')
    self.assertIn('Bias (F/M): -', gap_scorer.run_scorer(self.gold, self.system))

  def test_missing_predictions_penalized_once_per_pair(self):
    gold = gap_scorer.read_annotations(self.gold, is_gold=True)
    system = {'M': gold['M']}
    messages = io.StringIO()
    with contextlib.redirect_stdout(messages):
      scores = gap_scorer.calculate_scores(gold, system)
    self.assertEqual(scores[None].false_negatives, 2)
    self.assertEqual(scores[Gender.FEMININE].false_negatives, 2)
    self.assertEqual(messages.getvalue().count('Missing output for F'), 1)
    self.assertNotIn('F', system)

  def test_empty_output_rejected(self):
    self.system.write_text('')
    with self.assertRaisesRegex(ValueError, 'No system'):
      gap_scorer.run_scorer(self.gold, self.system)


if __name__ == '__main__':
  unittest.main()
