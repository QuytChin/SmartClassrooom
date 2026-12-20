"""Blind per-head orientation annotation on local video frames."""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2

try:
    from .label_video import load_frame_list
    from .region import Region, add_region
except ImportError:
    from label_video import load_frame_list
    from region import Region, add_region

FIELDS = ["record_type", "session_id", "split", "frame", "timestamp_seconds",
          "x1", "y1", "x2", "y2", "pose_label", "region", "target", "annotation_status"]
LABELS = {ord("1"): "board", ord("2"): "other", ord("3"): "unknown"}


def annotate(image, frame, region=Region()):
    window = "SmartClassroom - Gan nhan huong dau"
    boxes = []
    start = None
    h, w = image.shape[:2]
    scale = min(1.0, 1080 / max(1, w), 620 / max(1, h))
    display_w, display_h = max(1, round(w * scale)), max(1, round(h * scale))

    def mouse(event, x, y, flags, _param):
        nonlocal start
        x, y = round(x / scale), round(y / scale)
        if event == cv2.EVENT_LBUTTONDOWN:
            start = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and start is not None:
            x1, x2 = sorted((start[0], x))
            y1, y2 = sorted((start[1], y))
            if x2-x1 >= 4 and y2-y1 >= 4:
                boxes.append([x1, y1, x2, y2, ""])
            start = None

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, display_w, display_h + 70)
    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            canvas = image.copy()
            region.draw(canvas)
            for i, (x1,y1,x2,y2,label) in enumerate(boxes):
                color = {"board":(0,220,80),"other":(0,150,255),
                         "unknown":(200,180,100),"":(0,230,255)}[label]
                cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
                cv2.putText(canvas,f"{i+1}:{label or '?'}",(x1,max(18,y1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX,.55,color,2)
            if scale != 1:
                canvas = cv2.resize(canvas, (display_w, display_h), interpolation=cv2.INTER_AREA)
            footer = cv2.copyMakeBorder(canvas,0,70,0,0,cv2.BORDER_CONSTANT)
            cv2.putText(footer,f"Frame {frame} | Box {len(boxes)} | 1 bang, 2 khac, 3 khong ro",
                        (10,h+25),cv2.FONT_HERSHEY_SIMPLEX,.58,(0,230,255),2)
            cv2.putText(footer,"Drag box; label latest | U undo | Enter save frame | Esc incomplete",
                        (10,h+52),cv2.FONT_HERSHEY_SIMPLEX,.52,(240,240,240),1)
            cv2.imshow(window,footer)
            key=cv2.waitKey(60)&0xff
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                return None
            if key in LABELS and boxes:
                boxes[-1][4]=LABELS[key]
            elif key in (ord("u"),ord("U")) and boxes:
                boxes.pop()
            elif key in (10,13) and all(b[4] for b in boxes):
                return [tuple(b) for b in boxes]
    finally:
        cv2.destroyWindow(window)


def label(args, ask=annotate):
    cap=cv2.VideoCapture(str(args.video))
    try:
        fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps<1:
            raise ValueError("Video không mở được hoặc FPS không hợp lệ.")
        selected=load_frame_list(args.frame_list) if args.frame_list else None
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            writer.writeheader()
            index=second=selected_index=0
            complete=False
            def marker(status):
                writer.writerow(dict(record_type="session",session_id=args.session,
                    split=args.split,region=str(args.region),target="heads",
                    annotation_status=status))
                stream.flush()
            try:
                while True:
                    ok,image=cap.read()
                    if not ok:
                        if index==0:
                            raise ValueError("Video không có frame.")
                        if selected and selected_index<len(selected):
                            raise ValueError(f"Video kết thúc trước frame {selected[selected_index]}.")
                        marker("complete")
                        complete=True
                        return second
                    index+=1
                    target=(selected[selected_index] if selected and selected_index<len(selected)
                            else (1+round(second*fps) if selected is None else None))
                    if target is None:
                        return second
                    if index!=target:
                        continue
                    boxes=ask(image,index,args.region)
                    if boxes is None:
                        return second
                    left,top,right,bottom=args.region.pixels(image.shape[1],image.shape[0])
                    checked=[]
                    for box in boxes:
                        x1,y1,x2,y2,label_name=box
                        if label_name not in ("board","other","unknown"):
                            raise ValueError("Mỗi box cần nhãn 1/2/3.")
                        if not (0<=x1<x2<=image.shape[1] and 0<=y1<y2<=image.shape[0]
                                and left<=(x1+x2)/2<right and top<=(y1+y2)/2<bottom):
                            raise ValueError("Box không hợp lệ hoặc tâm ngoài vùng quan sát.")
                        checked.append(box)
                    if not checked:
                        writer.writerow(dict(record_type="frame",session_id=args.session,
                            split=args.split,frame=index,timestamp_seconds=(index-1)/fps,
                            region=str(args.region),target="heads"))
                    else:
                        for x1,y1,x2,y2,label_name in checked:
                            writer.writerow(dict(record_type="head",session_id=args.session,
                                split=args.split,frame=index,timestamp_seconds=(index-1)/fps,
                                x1=x1,y1=y1,x2=x2,y2=y2,pose_label=label_name,
                                region=str(args.region),target="heads"))
                    stream.flush()
                    second+=1
                    if selected:
                        selected_index+=1
                        if selected_index==len(selected):
                            marker("complete")
                            complete=True
                            return second
            finally:
                if not complete:
                    marker("incomplete")
    finally:
        cap.release()


def main():
    sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    sys.stderr.reconfigure(encoding="utf-8",errors="replace")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--session",required=True,type=int)
    parser.add_argument("--split",required=True,choices=("train","val","test"))
    parser.add_argument("--frame-list",type=Path,
                        help="CSV chỉ có cột frame, thường tạo mù từ manifest")
    add_region(parser)
    args=parser.parse_args()
    try:
        print(f"Đã gán hướng cho {label(args)} frame.")
    except (OSError,ValueError,cv2.error) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()

