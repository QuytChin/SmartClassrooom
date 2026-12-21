import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluation.experiments import FIELDS,initialize,summarize
from evaluation.ablation import transform,match_boxes,run
from vision.preprocess import ImagePreprocessor


class ExperimentTests(unittest.TestCase):
    def test_empty_template_is_unmeasured(self):
        with TemporaryDirectory() as temp:
            initialize(temp)
            with (Path(temp)/'trials.csv').open(encoding='utf-8-sig',newline='') as stream:
                self.assertEqual(summarize(csv.DictReader(stream)),{'status':'CHƯA ĐO','attempts':0})
            with self.assertRaises(ValueError): run(Path(temp)/'images.jsonl',Path(temp)/'thresholds.json',Path(temp)/'result.csv')
            with self.assertRaises(FileExistsError): initialize(temp)

    def test_metrics_separate_identity_pad_and_final_decision(self):
        def row(tid,condition,**values):
            record={k:'' for k in FIELDS}
            record.update(trial_id=tid,person_id=tid,capture_session=tid,split='test',condition=condition)
            record.update(values); return record
        result=summarize([row('1','genuine',identity_correct='1',pad_accept='0',final_accept='0'),
                          row('2','impostor',pad_accept='1',final_accept='1'),
                          row('3','print',pad_accept='1',final_accept='0')])['results']['test']
        self.assertEqual(result['identity_error_genuine']['value'],0)
        self.assertEqual(result['PAD_BPCER']['value'],1)
        self.assertEqual(result['FAR_final_impostor']['value'],1)
        self.assertEqual(result['PAD_APCER_by_attack']['print']['value'],1)
        self.assertIsNone(result['PAD_APCER_by_attack']['replay']['value'])

    def test_invalid_and_leaked_trials_rejected(self):
        row=dict(trial_id='1',person_id='P',capture_session='C',condition='genuine',split='test')
        with self.assertRaises(ValueError): summarize([row,row])
        with self.assertRaises(ValueError): summarize([row,{**row,'trial_id':'2','split':'validation'}])

    def test_paired_transforms_and_ground_truth_matching(self):
        image=np.full((40,40,3),20,np.uint8); original=image.copy(); processor=ImagePreprocessor()
        for variant in ('raw','gamma','clahe','adaptive'):
            enhanced=transform(image,variant,processor)
            self.assertEqual(enhanced.shape,image.shape)
        np.testing.assert_array_equal(image,original)
        self.assertEqual(match_boxes([dict(box=(0,0,20,20)),dict(box=(0,0,20,20))],
                                    [dict(box=(0,0,20,20),student_id='P')]).__len__(),1)
