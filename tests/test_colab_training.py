"""Prevent unreviewed proposals and same-session validation leakage."""
import json
from pathlib import Path
import tempfile
import unittest

from pickvar.colab_training import build_dataset, validate_labels, extract_queue


class ColabDataTests(unittest.TestCase):
    def test_bad_coordinates_or_proposal_confidence_are_not_labels(self):
        for text in ['0 .1 .2 .03 .04 .9', '1 .1 .2 .03 .04', '0 nan .2 .03 .04',
                     '0 .1 .2 0 .04', '0 .1 .2 2 .04']:
            with self.assertRaises(ValueError):
                validate_labels(text)
        validate_labels('')
        validate_labels('0 .1 .2 .03 .04\n0 .5 .6 .02 .03\n')

    def test_only_reviewed_labels_enter_train_and_all_new_clips_stay_out_of_val(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            replay, labels = root/'replay', root/'labels'
            labels.mkdir()
            for split in ['train', 'val']:
                for folder in ['images', 'labels']:
                    (replay/folder/split).mkdir(parents=True)
                (replay/'images'/split/'old.jpg').write_bytes(b'old image')
                (replay/'labels'/split/'old.txt').write_text('0 .5 .5 .01 .01\n')
            (replay/'manifest.json').write_text(json.dumps({'train':['old_train'], 'val':['old_val']}))
            rows = []
            for video in range(4):
                for n in range(10):
                    key=f'train_1588_{video}_{n:06d}'
                    image=root/(key+'.jpg');image.write_bytes(b'image')
                    rows.append(dict(id=key, image=str(image), video=f'v{video}', group='session_1588'))
                    if n < 8:
                        (labels/(key+'.txt')).write_text('0 .5 .5 .01 .01\n' if n < 6 else '')
            data = build_dataset(rows, labels, replay, root/'datasets', min_per_video=8)
            manifest = json.loads((data.parent/'review_manifest.json').read_text())
            self.assertEqual(manifest['new_positive'],24)
            self.assertEqual(manifest['new_negative'],8)
            self.assertEqual(len(list((data.parent/'labels/train').glob('*.txt'))),33)
            self.assertEqual(len(list((data.parent/'labels/val').glob('*.txt'))),1)
            self.assertFalse(list((data.parent/'labels/val').glob('train_1588*')))
            # Deleting a reviewed label invalidates eligibility; cached datasets
            # and unreviewed proposals must not silently fill the missing review.
            (labels/(rows[0]['id']+'.txt')).unlink()
            with self.assertRaisesRegex(ValueError,'Chưa đủ nhãn'):
                build_dataset(rows, labels, replay, root/'datasets', min_per_video=8)

    def test_multiple_session_groups_require_an_explicit_split_instead_of_random_frames(self):
        with self.assertRaisesRegex(ValueError,'một nhóm'):
            build_dataset([dict(group='one'),dict(group='two')],'.','.','.')

    def test_extraction_keeps_native_frame_indices_at_sixty_fps(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);video=root/'short.avi'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),60.,(64,48))
            for i in range(60):writer.write(np.full((48,64,3),i,np.uint8))
            writer.release()
            rows=extract_queue(root,root/'images',dict(new_session='session_1588',
                               videos=[dict(name=video.name,bytes=video.stat().st_size)]),per_video=4)
            self.assertEqual([r['frame'] for r in rows],[0,19,39,59])
            self.assertAlmostEqual(rows[-1]['time'],59/60)
            self.assertTrue(all(Path(r['image']).is_file() for r in rows))


if __name__=='__main__':unittest.main()
