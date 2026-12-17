import copy
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.urbanchange.audit import audit_data
from src.urbanchange.config import DEFAULTS, load_config, normalize_config
from src.urbanchange.data import ChangeDataset, decode_mask, discover_pairs, load_pair
from src.urbanchange.train import _manifest, _resume_signature, run_training
from tests.test_training import TinyChange

FOLDERS = {'a':'A','b':'B','label':'label'}


def make_levir(root, split, name=None):
    name = name or split+'_1'
    x = np.arange(32*40,dtype=np.uint16).reshape(32,40)
    rgb = np.repeat((x % 256).astype(np.uint8)[...,None],3,2)
    mask = ((x % 5) == 0).astype(np.uint8)*255
    for folder, array in (('A',rgb),('B',rgb),('label',mask)):
        p = root/split/folder/(name+'.png'); p.parent.mkdir(parents=True,exist_ok=True)
        Image.fromarray(array).save(p)


class LevirTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for split in ('train','val','test'): make_levir(self.root/'data',split)

    def config(self):
        cfg = copy.deepcopy(DEFAULTS); cfg['device']='cpu'
        cfg['data'].update(root=str(self.root/'data'),folders=FOLDERS,kind='LEVIR-CD',patch_size=32)
        cfg['train'].update(run_dir=str(self.root/'run'),amp=False,epochs=2,max_updates=1)
        return cfg

    def test_single_mask_and_metadata_collate_without_fake_demolition_mask(self):
        pairs = discover_pairs(self.root/'data',folders=FOLDERS)
        record = pairs['train'][0]; self.assertIsNone(record.dem)
        _,_,target = load_pair(record)
        np.testing.assert_array_equal(target, np.asarray(Image.open(record.new))//255)
        sample = next(iter(DataLoader(ChangeDataset(pairs['train'],32,training=True),num_workers=0)))
        self.assertEqual(sample['M'].dtype,torch.long)
        self.assertEqual(set(sample['M'].unique().tolist()),{0,1})
        self.assertEqual(sample['path_dem'],[''])
        self.assertEqual(sample['label_semantics'],['binary_change'])
        entries,_ = _manifest(pairs)
        self.assertTrue(all(len(entry['files'])==3 for entry in entries))

    def test_missing_labels_and_cross_split_ids_still_fail(self):
        p=self.root/'data'/'train'/'label'/'train_1.png'; p.unlink()
        with self.assertRaisesRegex(ValueError,'missing|unmatched'):
            discover_pairs(self.root/'data',folders=FOLDERS)
        make_levir(self.root/'data','train'); make_levir(self.root/'data','val','train_1')
        with self.assertRaisesRegex(ValueError,'split'):
            discover_pairs(self.root/'data',folders=FOLDERS)

    def test_grayscale_levir_labels_are_thresholded_without_modifying_files(self):
        record=discover_pairs(self.root/'data',folders=FOLDERS)['train'][0]
        raw=np.zeros((32,40),dtype=np.uint8)
        raw[0,:7]=[0,1,127,128,156,254,255]
        Image.fromarray(raw).save(record.new)
        before=record.new.read_bytes()
        _,_,mask=load_pair(record)
        np.testing.assert_array_equal(mask[0,:7],[0,0,0,1,1,1,1])
        self.assertEqual(record.new.read_bytes(),before)
        batch=next(iter(DataLoader(ChangeDataset([record],32,training=True),num_workers=0)))
        self.assertEqual(batch['M'].dtype,torch.long)
        self.assertTrue(set(batch['M'].unique().tolist()).issubset({0,1}))

    def test_binary_01_masks_stay_positive_and_s2_decoder_stays_strict(self):
        record=discover_pairs(self.root/'data',folders=FOLDERS)['train'][0]
        raw=np.zeros((32,40),dtype=np.uint8); raw[1,1]=1
        Image.fromarray(raw).save(record.new)
        self.assertEqual(load_pair(record)[2][1,1],1)
        raw[1,1]=254; Image.fromarray(raw).save(record.new)
        with self.assertRaisesRegex(ValueError,'non-binary'):
            decode_mask(record.new)

    def test_grayscale_label_audit_uses_the_same_decoder_as_training(self):
        record=discover_pairs(self.root/'data',folders=FOLDERS)['train'][0]
        raw=np.full((32,40),156,dtype=np.uint8); Image.fromarray(raw).save(record.new)
        report=audit_data(self.root/'data',self.root/'gray_audit',samples_per_split=1,folders=FOLDERS)
        self.assertEqual(report['samples'][0]['change_ratio'],1.)
        self.assertEqual(report['samples'][0]['label']['values'],[156])

    def test_audit_uses_single_label_semantics_and_levir_counts(self):
        report=audit_data(self.root/'data',self.root/'audit',samples_per_split=1,folders=FOLDERS)
        self.assertEqual(report['expected_counts'],{'train':445,'val':64,'test':128})
        self.assertEqual(report['label_mode'],'single_binary_mask')
        self.assertIn('label',report['samples'][0])
        self.assertEqual(report['header_pairs_checked'],3)

    def test_explicit_audit_counts_do_not_assume_all_single_mask_data_is_levir(self):
        expected={'train':1,'val':1,'test':1}
        report=audit_data(self.root/'data',self.root/'custom_audit',samples_per_split=1,
                          folders=FOLDERS,expected_counts=expected)
        self.assertEqual(report['expected_counts'],expected)
        self.assertTrue(report['counts_match_expected'])
        self.assertEqual(report['label_mode'],'single_binary_mask')

    def test_audit_reference_counts_are_validated_but_do_not_change_resume(self):
        a=self.config(); b=copy.deepcopy(a)
        b['data']['expected_counts']={'train':800,'val':100,'test':200}
        self.assertEqual(_resume_signature(a),_resume_signature(b))
        for counts in ({'train':800}, {'train':True,'val':100,'test':200},
                       {'train':-1,'val':100,'test':200}):
            with self.assertRaises(ValueError):
                normalize_config({'data':{'expected_counts':counts}})

    def test_training_checkpoint_resume_accepts_three_file_manifest(self):
        cfg=self.config()
        with patch('src.urbanchange.models.build_model',side_effect=lambda _:TinyChange()), \
                patch('src.urbanchange.environment.capture_environment'), contextlib.redirect_stdout(io.StringIO()):
            first=run_training(cfg)
            cfg['train']['max_updates']=2
            second=run_training(cfg,self.root/'run'/'last.pt')
        self.assertEqual(first['global_step'],1); self.assertEqual(second['global_step'],2)

    def test_low_disk_fails_before_creating_run_directory(self):
        cfg=self.config(); cfg['train']['min_free_disk_gb']=2
        with patch('src.urbanchange.train.shutil.disk_usage') as disk:
            disk.return_value.free=1024
            with self.assertRaisesRegex(OSError,'disk|Disk'):
                run_training(cfg)
        self.assertFalse((self.root/'run').exists())

    def test_new_training_config_is_isolated_and_uses_no_levir_task_checkpoint(self):
        cfg=load_config('configs/changeformer_levir_train.json')
        self.assertEqual(cfg['data']['root'],'data/LEVIR_CD')
        self.assertEqual(cfg['data']['folders'],FOLDERS)
        self.assertIsNone(cfg['train']['pretrained'])
        self.assertEqual(cfg['loss']['name'],'ce')
        self.assertEqual(cfg['train']['min_free_disk_gb'],2)

    def test_operational_disk_guard_does_not_change_resume_training_signature(self):
        first=self.config(); second=copy.deepcopy(first)
        first['train']['min_free_disk_gb']=0; second['train']['min_free_disk_gb']=3
        self.assertEqual(_resume_signature(first),_resume_signature(second))


if __name__=='__main__': unittest.main()
