"""Regression tests for reading and scoring GAP annotations on Python 3."""

import contextlib
import csv
import io
from pathlib import Path
import subprocess
import sys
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

  def test_missing_header_never_drops_the_first_example(self):
    lines = self.gold.read_text(encoding='utf-8-sig').splitlines(keepends=True)
    self.gold.write_text(''.join(lines[1:]), encoding='utf-8')
    self.system.write_text('M\tfalse\ttrue\nF\tfalse\ttrue\n')
    with self.assertRaisesRegex(ValueError, 'header'):
      gap_scorer.run_scorer(self.gold, self.system)

  def test_field_order_does_not_swap_a_and_b_scores(self):
    with self.gold.open(encoding='utf-8-sig', newline='') as stream:
      rows = list(csv.reader(stream, delimiter='\t'))
    for row in rows:
      row[6], row[9] = row[9], row[6]
    with self.gold.open('w', encoding='utf-8', newline='') as stream:
      csv.writer(stream, delimiter='\t').writerows(rows)
    self.system.write_text('M\ttrue\tfalse\nF\tfalse\ttrue\n')
    self.assertEqual(gap_scorer.run_scorer(self.gold, self.system).count('f1: 100.0'), 3)

  def test_duplicate_header_and_truncated_gold_row_are_rejected(self):
    original = self.gold.read_text(encoding='utf-8-sig')
    for data, error in [(original.replace('B-coref', 'A-coref'), 'header'),
                        (original.rstrip(), 'line 3')]:
      with self.subTest(error=error):
        self.gold.write_text(data, encoding='utf-8')
        with self.assertRaisesRegex(ValueError, error):
          gap_scorer.read_annotations(self.gold, is_gold=True)

  def test_strict_mode_requires_one_valid_prediction_per_gold_example(self):
    complete = 'M\ttrue\tfalse\nF\tfalse\ttrue\n'
    for data, error in [
        (complete + 'M\tfalse\tfalse\n', 'Duplicate'),
        (complete + 'Extra\tfalse\tfalse\n', '1 unknown'),
        ('F\tfalse\ttrue\n', '1 missing'),
        ('X\tfalse\ttrue\n', '2 missing.*1 unknown'),
        (complete.replace('true', 'maybe'), 'label on line 1'),
        (complete.rstrip()[:-5], 'line 2'),
    ]:
      with self.subTest(data=data):
        self.system.write_text(data)
        with self.assertRaisesRegex(ValueError, error):
          gap_scorer.run_scorer(self.gold, self.system, strict=True)
    self.system.write_text(complete)
    self.assertEqual(gap_scorer.run_scorer(self.gold, self.system, strict=True),
                     gap_scorer.run_scorer(self.gold, self.system))

  def test_lenient_scoring_still_uses_first_prediction_and_warns_on_unknown_ids(self):
    self.system.write_text('M\ttrue\tfalse\nM\tfalse\ttrue\nX\ttrue\tfalse\n')
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
      card = gap_scorer.run_scorer(self.gold, self.system)
    self.assertIn('Overall recall: 33.3 precision: 100.0 f1: 50.0', card)
    self.assertIn('1 unknown', output.getvalue())

  def test_strict_cli_exits_without_a_scorecard_on_mismatched_ids(self):
    self.system.write_text('X\ttrue\tfalse\n')
    result = subprocess.run(
        [sys.executable, '-B', gap_scorer.__file__, '--strict',
         '--gold_tsv', str(self.gold), '--system_tsv', str(self.system)],
        capture_output=True, text=True, timeout=10)
    self.assertEqual(result.returncode, 2)
    self.assertEqual(result.stdout, '')
    self.assertIn('2 missing', result.stderr)
    self.assertNotIn('Traceback', result.stderr)


if __name__ == '__main__':
  unittest.main()
