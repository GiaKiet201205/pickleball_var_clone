"""Review existing court points on a video and confirm their use by the web API.

No retraining and no changes to the original top.json/side.json. Press Y only
when the projected lines align with the actual court in this exact video.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
from pickvar.config import ROOT,load_config,path_of
from pickvar.court import CourtHomography,draw_court_on_image
from pickvar.video_io import list_videos
from pickvar.calibration_registry import register_calibration


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cam',required=True,choices=['side'])
    parser.add_argument('--video',type=Path)
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--frame',type=int,default=0)
    parser.add_argument('--preview-only',action='store_true')
    args=parser.parse_args();cfg=load_config();folder=path_of(cfg,'calibration')
    videos=list_videos(path_of(cfg,'videos')/args.cam)
    video=args.video or (videos[0] if videos else None)
    if video is None:parser.error('Chưa có video. Truyền --video đường_dẫn_video.')
    source=args.calibration or folder/f'{args.cam}.json'
    h=CourtHomography.load(source)
    cap=cv2.VideoCapture(str(video));cap.set(cv2.CAP_PROP_POS_FRAMES,args.frame)
    ok,frame=cap.read();cap.release()
    if not ok:parser.error('Không đọc được frame video.')
    height,width=frame.shape[:2]
    if h.meta.get('image_size')!=[width,height]:
        parser.error('Kích thước ảnh khác hiệu chuẩn cũ. Cần hiệu chuẩn đúng góc video này bằng script 06.')
    preview=draw_court_on_image(frame.copy(),h)
    for point in h.meta.get('points',[]):
        x,y=map(round,point['image']);cv2.circle(preview,(x,y),4,(0,0,255),-1)
        cv2.putText(preview,str(point['id']),(x+6,y-5),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),2)
    output=ROOT/'outputs/court_calibration_review';output.mkdir(parents=True,exist_ok=True)
    destination=output/f'{args.cam}_review.jpg';cv2.imwrite(str(destination),preview)
    print('Video:',video)
    print('Ảnh kiểm tra:',destination)
    print('Sai số khớp mốc cũ (cm):',h.meta.get('rms_cm','chưa có'))
    if args.preview_only:
        print('Chỉ tạo ảnh xem trước, chưa liên kết hiệu chuẩn.');return
    scale=min(1.,1200/width,850/height)
    display=cv2.resize(preview,None,fx=scale,fy=scale)
    cv2.putText(display,'Y: confirm aligned court | Q: cancel',(12,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,255),2)
    window='Review court calibration for this video'
    cv2.imshow(window,display)
    while cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)>=1:
        key=cv2.waitKey(50)&255
        if key in (ord('y'),ord('Y')):
            path=register_calibration(h,video,args.cam,[width,height],folder,args.frame)
            print('Đã xác nhận:',path)
            print('Phân tích lại đúng video này trên web để dùng hiệu chuẩn đã lưu.');break
        if key in (ord('q'),27):
            print('Đã huỷ, không thay đổi hiệu chuẩn.');break
    cv2.destroyAllWindows()


if __name__=='__main__':main()
