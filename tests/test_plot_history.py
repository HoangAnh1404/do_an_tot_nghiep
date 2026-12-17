"""Plot data must match recorded metrics without touching training or Torch."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts import plot_history


def record(epoch, f1=.5, scope='full_val', pairs=100):
    return {'epoch_next':epoch,'next_batch':0,'global_step':epoch*800,
            'learning_rate':1e-4,'data_kind':'S2Looking_small_binary_label',
            'train':{'loss':.8/epoch,'batches':800},
            'val':{'loss':.6/epoch,'precision':f1,'recall':f1,'f1':f1,
                   'iou':f1/(2-f1),'scope':scope,'evaluated_pair_count':pairs}}


class HistoryPlotTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); self.path=self.root/'history.jsonl'

    def write(self, values):
        self.path.write_text(''.join(json.dumps(r)+'\n' for r in values),encoding='utf-8')

    def test_only_completed_latest_epoch_records_and_unfinished_tail_are_used(self):
        a,b=record(1,.2),record(2,.4)
        partial=record(1,.1);partial['next_batch']=5
        self.write([partial,a,record(2,.3),b])
        with self.path.open('a') as f:f.write('{"epoch_next":3')
        rows,meta=plot_history.read_history(self.path)
        self.assertEqual([r['epoch'] for r in rows],[1,2])
        self.assertEqual(rows[-1]['val_f1'],.4)
        self.assertEqual(meta['skipped_partial_records'],1)
        self.assertEqual(meta['duplicate_epoch_records'],1)
        self.assertTrue(meta['ignored_unfinished_tail'])

    def test_malformed_middle_records_and_mixed_validation_scope_fail(self):
        self.path.write_text(json.dumps(record(1))+'\nBAD\n'+json.dumps(record(2))+'\n')
        with self.assertRaises(ValueError):plot_history.read_history(self.path)
        self.write([record(1),record(2,scope='selected_val_subset',pairs=1)])
        with self.assertRaisesRegex(ValueError,'scope'):plot_history.read_history(self.path)
        a,b=record(1,pairs=1),record(2,pairs=1)
        a['val']['evaluated_pair_ids']=['first']; b['val']['evaluated_pair_ids']=['other']
        self.write([a,b])
        with self.assertRaisesRegex(ValueError,'scope'):plot_history.read_history(self.path)

    def test_correlation_is_correct_and_constant_or_one_sample_is_undefined(self):
        names=['x','y','z','constant']
        rows=[dict(x=x,y=2*x,z=-x,constant=4) for x in (1,2,3)]
        matrix=plot_history.correlations(rows,names)
        self.assertAlmostEqual(matrix[0][1],1.)
        self.assertAlmostEqual(matrix[0][2],-1.)
        self.assertIsNone(matrix[0][3]);self.assertIsNone(matrix[3][3])
        self.assertIsNone(plot_history.correlations(rows[:1],names)[0][0])
        self.assertIsNone(plot_history.correlations([{'x':.1}]*3,['x'])[0][0])
        json.dumps(matrix,allow_nan=False)

    def test_cli_exports_scope_and_metrics_from_same_snapshot(self):
        self.write([record(1,.2),record(2,.6),record(3,.4)])
        (self.root/'config.json').write_text(json.dumps({'loss':{'name':'ce'}}))
        output=self.root/'plots'
        with contextlib.redirect_stdout(io.StringIO()):
            plot_history.main(['--history',str(self.path),'--output-dir',str(output)])
        for name in ('loss_curve','metrics_curve','correlation_scatter','correlation_matrix'):
            self.assertTrue((output/(name+'.png')).is_file(),name)
            self.assertTrue((output/(name+'.svg')).is_file(),name)
        report=json.loads((output/'loss_curve.json').read_text())
        self.assertEqual(report['best_epoch'],2)
        self.assertEqual(report['validation_scope'],'full_val')
        self.assertEqual(report['evaluated_pair_count'],100)
        self.assertFalse(report['smoothing'])
        self.assertTrue((output/'metrics_history.csv').is_file())
        self.assertTrue((output/'correlation_matrix.csv').is_file())


if __name__=='__main__':unittest.main()
