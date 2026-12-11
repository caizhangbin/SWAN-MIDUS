"""Small integration test using generated Stata files instead of study data."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTest(unittest.TestCase):
    def test_separate_stages(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            results = Path(tmp) / 'results'
            rng = np.random.default_rng(42)
            for study in ('ICPSR_04652', 'ICPSR_36532'):
                folder = data / 'MIDUS' / study / 'DS0001'
                folder.mkdir(parents=True)
                x = rng.normal(size=240)
                df = pd.DataFrame({'M2ID': np.arange(1,241), 'PAIN': x+10,
                                   'SLEEP': x+rng.normal(size=240)+10,
                                   'FATIGUE': (x>0).astype(int)})
                df.to_stata(folder/'synthetic.dta', write_index=False,
                            variable_labels={'M2ID':'Participant ID','PAIN':'Back pain severity',
                                             'SLEEP':'Sleep difficulty severity','FATIGUE':'Fatigue'},
                            value_labels={'FATIGUE':{0:'No',1:'Yes'}})
            inventory = results/'cross_dataset_inventory'
            discovery = results/'association_discovery'
            qc = results/'measurement_quality_control'
            harmonization = results/'cross_cohort_harmonization'
            validation = results/'statistical_validation'
            env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')

            def run(script, *args):
                proc = subprocess.run([sys.executable, str(ROOT/script), *map(str,args)],
                                      cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(proc.returncode,0,proc.stdout+'\n'+proc.stderr)

            run('code/dataset_inventory.py','--root',data,'--out',inventory)
            run('code/association_discovery.py','--root',data,'--inventory',inventory/'all_variables.csv',
                '--out',discovery,'--threads',1)
            run('code/measurement_quality_control.py','--discovery-dir',discovery,'--out',qc)
            run('code/cross_cohort_harmonization.py','--discovery-dir',discovery,'--qc-dir',qc,'--out',harmonization)
            run('code/statistical_validation.py','--discovery-dir',discovery,'--harmonization-dir',harmonization,
                '--out',validation,'--full-fdr')
            for name,prefix,options in [('random_forest','rf',('--trees',10,'--threads',1)),
                                        ('elastic_net','en',())]:
                run(f'code/swan_midus_{name}.py','--root',data,'--audit',discovery/'full_variable_audit.csv',
                    '--out',results/name,*options)
                summary = json.loads((results/name/f'{prefix}_summary.json').read_text())
                self.assertEqual(summary['status_counts']['ok'],6)
            run('scripts/verify_run.py','--results',results)
            run('scripts/verify_run.py','--results',results,'--stage','random_forest','--stage','elastic_net')
            summary = json.loads((validation/'statistical_validation_summary.json').read_text())
            self.assertEqual(summary['full_discovery_fdr_scan']['n_discovery_tests_in_fdr_family'],6)
            self.assertEqual(summary['full_discovery_fdr_scan']['candidate_p_values_not_located_in_original_discovery'],0)


if __name__ == '__main__':
    unittest.main()
