"""Check published claims against the compact numerical snapshot, without run archives."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

REPORT=Path(__file__).resolve().parents[1]
ROOT=REPORT.parent
sys.path.insert(0,str(ROOT/'topubsrc'))
import model
from A_balance.src import experiment as a
from B_balance.src import experiment as b
from C_setpoint.src import experiment as c


class CurrentReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=json.loads(gzip.decompress((REPORT/'data/current.json.gz').read_bytes()))

    def test_current_code_configs_and_genomes_match_sources(self):
        for filename,digest in self.data['sources'].items():
            if filename.startswith('topubsrc/') and '/results/' not in filename:
                with self.subTest(source=filename):
                    self.assertEqual(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),digest)
        self.assertEqual(self.data['fitness_version'],model.FITNESS_VERSION)

    def test_tables_agree_with_full_metrics_and_actual_fitness(self):
        self.assertEqual(len(self.data['stages']),11)
        for row in self.data['stages']:
            for name,values in row['metrics'].items():
                with self.subTest(stage=row['id'],bank=name):
                    m=np.asarray(values);s=row['statistics'][name]
                    self.assertEqual(m.shape,(s['cases'],13))
                    self.assertTrue(np.isfinite(m).all())
                    np.testing.assert_array_equal(m[:,9:11]/row['simulation']['fitness_window_s'],m[:,11:13])
                    self.assertEqual(model.fitness(m,**row['fitness']),s['fitness'])
                    self.assertEqual(int(m[:,5].sum()),s['success'])
                    self.assertEqual(int(np.all(m[:,9:11]>0,axis=1).sum()),s['both_active'])
                    self.assertEqual(float(np.rad2deg(m[:,7]).mean()),s['late_rmse_deg'])

    def test_test_banks_can_be_rebuilt_without_archives(self):
        modules={'A_balance':a,'B_balance':b,'C_setpoint':c}
        for row in self.data['stages']:
            with self.subTest(stage=row['id']):
                generated=modules[row['experiment']].make_banks(row['configuration'])
                np.testing.assert_array_equal(generated['test'],row['test_cases'])

    def test_examples_do_not_select_successful_cases(self):
        for row in self.data['stages']:
            with self.subTest(stage=row['id']):
                expected=np.linspace(0,len(row['test_cases'])-1,10,dtype=int)
                np.testing.assert_array_equal(row['test_indices'],expected)
                if 'traces' in row:
                    for index,trace in zip(expected,row['traces']):
                        np.testing.assert_array_equal(trace[0][1:3],row['test_cases'][index][1:3])
                        self.assertTrue(np.all(np.diff(np.asarray(trace)[:,0])>0))

    def test_wide_c_and_times_do_not_claim_unqualified_improvement(self):
        rows={r['id']:r for r in self.data['stages']}
        self.assertEqual(rows['C2']['statistics']['test']['success'],408)
        parent=rows['C5']['statistics']['test'];child=rows['Cτ']['statistics']['test']
        self.assertEqual((parent['success'],child['success']),(278,246))
        self.assertGreater(child['fitness'],parent['fitness'])
        self.assertEqual(rows['Cτ']['selected_generation'],30)
        self.assertEqual(rows['Cτ']['training']['generations'],150)
        self.assertEqual(rows['Cτ']['training']['population'],45)
        self.assertEqual(self.data['tau120']['reports']['tau120']['test']['success'],0)

    def test_manual_variant_changes_only_four_times(self):
        base=next(r for r in self.data['stages'] if r['id']=='Cτ')
        variant=json.loads((REPORT/'data/tau120_genome.json').read_text())
        indices=[19,20,26,27]
        np.testing.assert_array_equal(np.delete(base['physical'],indices),np.delete(variant['physical'],indices))
        np.testing.assert_array_equal(np.array(variant['physical'])[indices],[120.]*4)


if __name__=='__main__':unittest.main()
