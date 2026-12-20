"""Local blind count annotation for one constant-frame-rate clip."""
import argparse
import csv
import math
import sys
from pathlib import Path

import cv2

if __package__:
    from .region import add_region
else:
    from region import add_region


def annotate(image, frame):
    digits = ""
    window = "SmartClassroom - Ground truth"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1100, 720)
    while True:
        canvas = cv2.copyMakeBorder(image, 0, 80, 0, max(0, 760-image.shape[1]),
                                    cv2.BORDER_CONSTANT)
        cv2.putText(canvas, f"Frame {frame} | Count: {digits}_", (10, len(image)+29),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 230, 255), 2)
        cv2.putText(canvas, "0-9: count | min-max: unsure | Backspace | Enter: save | Esc: stop",
                    (10, len(image)+61), cv2.FONT_HERSHEY_SIMPLEX, .6, (240, 240, 240), 1)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(80)
        if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            return None
        if key == 8:
            digits = digits[:-1]
        elif key == 45 and digits.isdigit():
            digits += "-"
        elif 48 <= key <= 57 and len(digits) < 11:
            digits += chr(key)
        elif key in (10, 13) and digits and not digits.endswith("-"):
            values = list(map(int, digits.split("-")))
            if values[0] <= values[-1]:
                return values


def load_frame_list(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["frame"]:
            raise ValueError("Danh sách mù phải chỉ có một cột: frame.")
        frames = []
        for row in reader:
            frame = int(row["frame"])
            if frame < 1 or frame in frames:
                raise ValueError("Frame trong danh sách phải dương và duy nhất.")
            frames.append(frame)
    if not frames:
        raise ValueError("Danh sách frame rỗng.")
    return sorted(frames)


def label(args, ask=annotate):
    cap = cv2.VideoCapture(str(args.video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps < 1:
            raise ValueError("Video phải đọc được và có FPS hợp lệ.")
        selected_frames = load_frame_list(args.frame_list) if getattr(args, "frame_list", None) else None
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["session_id", "split", "frame", "timestamp_seconds", "count_gt",
                             "ambiguous", "min_count", "max_count", "lighting", "distance",
                             "occlusion", "posture", "region", "target", "annotation_status"])
            index = second = selected_index = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    if index == 0:
                        raise ValueError("Video không có frame.")
                    if selected_frames is not None and selected_index < len(selected_frames):
                        writer.writerow([args.session,args.split,"","","","", "", "", args.lighting,
                                         args.distance,args.occlusion,args.posture,str(args.region),
                                         args.target,"incomplete"])
                        stream.flush()
                        raise ValueError(f"Video kết thúc trước frame được chọn {selected_frames[selected_index]}.")
                    writer.writerow([args.session,args.split,"","","","", "", "", args.lighting,
                                     args.distance,args.occlusion,args.posture,str(args.region),
                                     args.target,"complete"])
                    stream.flush()
                    return second
                index += 1
                if selected_frames is None:
                    if index != 1 + round(second * fps):
                        continue
                elif index != selected_frames[selected_index]:
                    if index > selected_frames[selected_index]:
                        raise ValueError("Frame list không tăng dần hoặc không khớp nguồn video.")
                    continue
                args.region.draw(image)
                values = ask(image, index)
                if values is None:
                    writer.writerow([args.session,args.split,"","","","", "", "", args.lighting,
                                     args.distance,args.occlusion,args.posture,str(args.region),
                                     args.target,"incomplete"])
                    stream.flush()
                    return second
                if values[0] < 0 or values[-1] < values[0] or (len(values) == 2 and values[0] == values[1]):
                    writer.writerow([args.session,args.split,"","","","", "", "", args.lighting,
                                     args.distance,args.occlusion,args.posture,str(args.region),
                                     args.target,"incomplete"])
                    stream.flush()
                    raise ValueError("Khoảng nhãn phải có min < max và count không âm.")
                uncertain = len(values) > 1
                writer.writerow([args.session, args.split, index, round((index-1)/fps, 3),
                                 "" if uncertain else values[0], str(uncertain).lower(),
                                 values[0], values[-1], args.lighting, args.distance,
                                 args.occlusion, args.posture, str(args.region), args.target])
                stream.flush()
                second += 1
                if selected_frames is not None:
                    selected_index += 1
                    if selected_index == len(selected_frames):
                        writer.writerow([args.session,args.split,"","","","", "", "", args.lighting,
                                         args.distance,args.occlusion,args.posture,str(args.region),
                                         args.target,"complete"])
                        stream.flush()
                        return second
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--session", required=True, type=int)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--lighting", choices=["sang", "binh_thuong", "toi", "nguoc_sang"])
    parser.add_argument("--distance", type=float, help="Khoảng cách theo mét")
    parser.add_argument("--occlusion", choices=["it", "vua", "nhieu"])
    parser.add_argument("--posture", choices=["ngoi", "dung", "hon_hop"])
    add_region(parser)
    parser.add_argument("--target", choices=("heads", "visible_people"), default="heads")
    parser.add_argument("--frame-list", type=Path,
                        help="CSV blind sampling manifest with only a frame column")
    args = parser.parse_args()
    if args.distance is not None and (not math.isfinite(args.distance) or args.distance <= 0):
        parser.error("Khoảng cách phải dương.")
    try:
        print(f"Đã ghi {label(args)} mẫu.")
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
