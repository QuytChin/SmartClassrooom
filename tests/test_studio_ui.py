import unittest
import numpy as np
from vision.camera_ui import render_studio_frame, CANVAS_W, CANVAS_H


class StudioUITests(unittest.TestCase):
    def render(self, **overrides):
        args=dict(video_bgr=None,analysis_size=(960,540),tracks_overlay=[],session_id=3,
                  class_name='XLAS_2026',camera_index=0,fps=0,elapsed_sec=0,head_count=0,
                  person_count=0,att_summary={},checked_in_students={},total_registered=0,
                  sync_error='',mode='camera',debug_mode=False,status_banner='',
                  buttons=[('switch_camera','Đổi camera'),('debug','Debug XLAS'),
                           ('capture_scan','Chụp quét'),('export_csv','Xuất CSV')],button_rects={})
        args.update(overrides)
        return render_studio_frame(**args),args['button_rects']

    def test_no_video_and_buttons(self):
        image,rects=self.render(sync_error='offline')
        self.assertEqual(image.shape,(CANVAS_H,CANVAS_W,3))
        self.assertEqual(len(rects),4)
        regions=list(rects.values())
        for x1,y1,x2,y2 in regions:
            self.assertTrue(0<=x1<x2<=CANVAS_W and 0<=y1<y2<=CANVAS_H)
        for a,b in zip(regions,regions[1:]):
            self.assertLessEqual(b[2],a[0])

    def test_portrait_frame_overflow_and_edge_track(self):
        image,_=self.render(video_bgr=np.zeros((1280,720,3),np.uint8),
            tracks_overlay=[dict(box=(-10,-20,960,540),color=(0,200,150),
                                 line1='Tên sinh viên rất dài '*12,line2='Hướng camera')],
            checked_in_students={str(i):{'full_name':'Nguyễn Văn A','time':'07:02:10'} for i in range(30)},
            total_registered=40)
        self.assertEqual(image.shape,(CANVAS_H,CANVAS_W,3))
